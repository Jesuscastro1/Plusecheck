"""CPU bag classifier. No target adaptation or enrollment labels."""

import math

import torch
from torch import nn


def windows(x, size):
    """Input in 25 ms frames. Anchor final full window to end, never pad."""
    n = x.shape[-2]
    if not n or size < 2:
        raise ValueError("empty recording or invalid size")
    starts = list(range(0, n - size + 1, size // 2))
    if not starts or starts[-1] != n - size:
        starts.append(max(0, n - size))
    chunks = [x[..., i : i + size, :] for i in starts]
    return torch.stack(
        [torch.cat((c.mean(-2), c.std(-2, correction=0)), -1) for c in chunks], -2
    ), [(i * 0.025, min(i + size, n) * 0.025) for i in starts]


class Spectrum(nn.Module):
    def __init__(self, norm, width):
        super().__init__()
        layers = []
        for a, b in [(2, 32), (32, 64), (64, 128)]:
            layers.extend(
                [
                    nn.Conv1d(a, a, 5, 2, 2, groups=a),
                    nn.Conv1d(a, b, 1),
                    nn.GroupNorm(4, b) if norm == "group" else nn.BatchNorm1d(b),
                    nn.SiLU(),
                ]
            )
        self.blocks = nn.Sequential(
            *layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(128, width)
        )

    def forward(self, x):
        return self.blocks(x.reshape(-1, 2, x.size(-1) // 2)).reshape(*x.shape[:-1], -1)


class Bag(nn.Module):
    def __init__(self, mode, norm=None, width=64):
        super().__init__()
        self.mode = mode
        self.encoder = nn.Sequential(nn.Linear(40, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU())
        self.head = nn.Linear(16, 1)
        if norm:
            self.encoder = Spectrum(norm, width)
            self.head = nn.Linear(width, 1)
        if mode == "attention":
            self.att = nn.Sequential(
                nn.Linear(width if norm else 16, 8), nn.Tanh(), nn.Linear(8, 1, bias=False)
            )

    def forward(self, x, mask=None):
        if mask is None:
            mask = torch.ones(x.shape[:-1], dtype=torch.bool, device=x.device)
        if mask.shape != x.shape[:-1] or not mask.any(-1).all():
            raise ValueError("each bag needs valid instances")
        valid = self.encoder(x[mask])
        h = valid.new_zeros((*mask.shape, valid.size(-1)))
        h[mask] = valid
        e = self.head(h).squeeze(-1)
        count = mask.sum(-1, keepdim=True)
        s = e.masked_fill(~mask, -math.inf)
        if self.mode == "attention":
            w = self.att(h).squeeze(-1).masked_fill(~mask, -math.inf).softmax(-1)
        elif self.mode == "mean":
            w = mask / count
        elif self.mode in ("max", "topk"):
            k = 1 if self.mode == "max" else min(3, e.size(-1))
            w = torch.zeros_like(e).scatter_(-1, s.topk(k).indices, 1) * mask / count.clamp(max=k)
        elif self.mode == "lse":
            w = s.softmax(-1)
        else:
            raise ValueError(self.mode)
        logit = (
            (w * e).sum(-1)
            if self.mode != "lse"
            else torch.logsumexp(s, -1) - count.squeeze(-1).log()
        )
        return dict(
            logit=logit, probability=logit.sigmoid(), weights=w, evidence=e.masked_fill(~mask, 0)
        )
