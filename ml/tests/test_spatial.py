import pytest
import torch
from pulsecheck_ml.models.conv_ae import ConvAutoencoder
from pulsecheck_ml.models.spatial import SpatialAE


def test_spatial_profile_and_gradients():
    model = SpatialAE()
    assert model.profile() == dict(
        parameters=259625,
        macs=27164672,
        weight_bytes=1038500,
        latent_values=512,
        input_values=4096,
        rf_frequency=15,
        rf_time=15,
    )
    x = torch.randn(2, 1, 128, 32)
    z = model.encode(x)
    assert z.shape == (2, 8, 16, 4)
    y = model.decode(z)
    assert y.shape == x.shape
    (x - y).square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    bn = model.encoder[1]
    stats = bn.running_mean.clone()
    assert bn.num_batches_tracked.item() == 1
    model.eval()
    with torch.no_grad():
        prediction = model(x)
        assert torch.equal(model(x), prediction)
        assert torch.equal(model.anomaly_heatmap(x), (x - prediction).square())
        torch.testing.assert_close(model.score_recording(x), (x - prediction).square().mean())
        assert torch.equal(stats, bn.running_mean)


@pytest.mark.parametrize("width", [None, 2, 4, 8, 16])
@pytest.mark.parametrize(
    "norm,kernel,dilation,rf", [("none", 5, 1, 29), ("group", 7, 1, 43), ("batch", 3, 2, 29)]
)
def test_variants(width, norm, kernel, dilation, rf):
    model = SpatialAE((16, 32, 64), width, norm, kernel, dilation).eval()
    x = torch.zeros(1, 1, 128, 32)
    assert model(x).shape == x.shape
    assert model.profile()["latent_values"] == model.encode(x).numel() == (width or 64) * 64
    assert model.profile()["rf_frequency"] == rf


def test_v2_control():
    v2 = ConvAutoencoder((32, 64, 8))
    control = SpatialAE((32, 64, 8), None, "none")
    control.load_state_dict(v2.state_dict())
    x = torch.randn(2, 1, 64, 32)
    assert torch.equal(v2(x), control(x))
    assert control.profile(64)["parameters"] == 65001
    with pytest.raises(ValueError):
        control(x[:, :, :63])
    with pytest.raises(ValueError):
        control.score_recording(x[:0])
