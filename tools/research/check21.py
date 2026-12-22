"""CPU invariants independent of the trained weights."""

import numpy as np
import torch
from run21 import KEYS, UNITS, Context, config, model, split


def verify():
    torch.set_num_threads(1)
    for m in ("fan", "pump"):
        for u in UNITS:
            train, proxy, val, test = split(m, u)
            assert len(set(train + proxy + val + list(test))) == 1072 and len(val) == 192
    for key in KEYS:
        cfg = config(key)
        n = 1 + (160000 - cfg.n_fft) // cfg.hop
        x = torch.randn(2, cfg.n_mels, n)
        net, width, hop = model(key)
        ctx = Context(x, width, hop, key == "Drop")
        assert torch.allclose(ctx.merge(ctx.windows(x).index_select(1, ctx.indices)), x, atol=1e-5)
        assert ctx.starts[-1] + width == n
        assert torch.count_nonzero(ctx.maps(torch.nn.Identity(), x)) == 0
        assert torch.isfinite(ctx.maps(net, x)).all()
        assert 648 * ctx.n % (512 if hop == 1 else 64) != 1
        if key == "Drop":
            assert np.insert(ctx.maps(net, x).numpy(), [2, 2], 0, axis=1).shape == tuple(x.shape)
    print(len(KEYS), "models, six splits passed")


if __name__ == "__main__":
    verify()
