"""Polyphase synthesis must be numerically equivalent before quantization."""

from pathlib import Path

import pytest
import torch
from torch import nn


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("size", [(1, 1), (4, 9), (16, 4)])
def test_equivalent(monkeypatch, bias, size):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools/research"))
    from polyphase import rewrite

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        deconv = nn.ConvTranspose2d(5, 3, 4, stride=2, padding=1, bias=bias)
        other = rewrite([deconv])
        x = torch.randn(2, 5, *size, requires_grad=True)
        y = deconv(x)
        z = other(x)
        torch.testing.assert_close(y, z)
        weights = torch.randn_like(y)
        torch.testing.assert_close(
            torch.autograd.grad(y, x, weights)[0], torch.autograd.grad(z, x, weights)[0]
        )


def test_wrong_geometry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools/research"))
    from polyphase import rewrite

    with pytest.raises(ValueError):
        rewrite([nn.ConvTranspose2d(3, 2, 3)])
