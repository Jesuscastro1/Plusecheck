import pytest
import torch

from experiments.v44.mil import Bag, windows
from experiments.v44.study import split


@pytest.mark.parametrize("mode", ["mean", "max", "topk", "lse", "attention"])
def test_mask(mode):
    net = Bag(mode).eval()
    x = torch.randn(2, 5, 40, requires_grad=True)
    mask = torch.arange(5)[None, :] < torch.tensor([[1], [4]])
    out = net(x, mask)
    assert not out["weights"][~mask].any()
    torch.testing.assert_close(out["weights"].sum(-1), torch.ones(2))
    for i, n in enumerate([1, 4]):
        torch.testing.assert_close(out["logit"][i], net(x[i : i + 1, :n])["logit"][0])
    out["logit"].sum().backward()
    assert torch.isfinite(x.grad).all() and not x.grad[~mask].any()
    with pytest.raises(ValueError):
        net(x, mask & False)


def test_coordinates():
    x = torch.ones(2, 23, 20)
    f, t = windows(x, 10)
    assert t[-1] == pytest.approx((0.325, 0.575))
    assert len(t) == f.size(1) == 4
    short, t = windows(x[:, :1], 20)
    assert short.isfinite().all() and t == [(0, 0.025)]


def test_machine_splits():
    for i in range(6):
        tr, v, c = split(i)
        assert sorted([*tr, v, c, i]) == list(range(6))


@pytest.mark.parametrize("norm", ["batch", "group"])
def test_spectral_padding(norm):
    net = Bag("attention", norm).eval()
    x = torch.randn(2, 3, 128)
    mask = torch.tensor([[True, True, False]] * 2)
    x[:, 2] = torch.nan
    torch.testing.assert_close(net(x, mask)["logit"], net(x[:, :2])["logit"])
