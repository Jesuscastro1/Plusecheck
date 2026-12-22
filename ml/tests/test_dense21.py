"""Dense architecture invariants without fitting weights or reading recordings."""

import csv
from pathlib import Path

import pytest
import torch
from torch import nn


@pytest.fixture(scope="module")
def dense_module():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools/research"))
        import dense21

        yield dense21
    torch.set_num_threads(previous)


@pytest.mark.parametrize(
    "key",
    [
        "DN1",
        "DN2",
        "DN3-11",
        "DN3-32",
        "DN4-4",
        "DN4-16",
        "DN4-32",
        "DN5-8",
        "DN5-16",
        "DN5-32",
        "DN6-layer",
        "DN6-none",
    ],
)
def test_dense(dense_module, key):
    model, context, hop = dense_module.dense(key)
    bins, frames, width, norm = dense_module.SPECS[key]
    assert frames == context and hop == (16 if norm == "hybrid" else 1)
    x = torch.randn(4, 1, bins, context, requires_grad=True)
    model.eval()
    z = model.encode(x)
    assert z.shape == (4, width)
    y = model.decode(z)
    assert y.shape == x.shape
    torch.testing.assert_close(y, model(x))
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert sum(isinstance(m, nn.BatchNorm1d) for m in model.modules()) == (
        9 if norm == "batch" else 0
    )
    assert sum(isinstance(m, nn.LayerNorm) for m in model.modules()) == (
        9 if norm == "layer" else 0
    )
    stats = dense_module.counts(model, x)
    size = bins * frames
    if norm == "hybrid":
        expected = 65001 + 256 * width * 2 + width + 256
        per_window = 7372800 + 2 * 256 * width
    else:
        per_window = 2 * size * 128 + 6 * 128**2 + 2 * 128 * width
        expected = per_window + size + (8 * 128 + width) * (1 if norm == "none" else 3)
    assert stats["parameters"] == expected and stats["weight_bytes"] == 4 * expected
    assert stats["macs_per_window"] == per_window and stats["latent_values"] == width
    with pytest.raises(ValueError):
        model(x.transpose(2, 3))


def test_profiles(dense_module):
    with (dense_module.DEST / "dense-example.csv").open() as f:
        rows = {r["key"]: r for r in csv.DictReader(f)}
    assert set(rows) == set(dense_module.SPECS) | {"V2", "V3.1"}
    for r in rows.values():
        count = 1 + (311 - int(r["context"]) + int(r["hop"]) - 1) // int(r["hop"])
        assert int(r["windows"]) == count
        assert int(r["macs_per_clip"]) == count * int(r["macs_per_window"])
        assert float(r["max_abs_error"]) < 1e-5
    with pytest.raises(ValueError):
        dense_module.dense("unsupported")


def test_export_when_installed(dense_module):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    for key in ("DN1", "DN5-8"):
        assert dense_module.probe(key)["max_abs_error"] < 1e-5
