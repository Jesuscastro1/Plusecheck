"""Spatial autoencoder research variants. V2 state dictionaries stay unchanged."""

from collections.abc import Sequence
from math import gcd
from typing import cast

from torch import Tensor, nn


class SpatialAE(nn.Module):
    """Three stride-two stages with optional pointwise latent projection.

    kernel and dilation vary only along the Mel axis. Inputs are NCHW
    patches, including when scoring the patches of one recording.
    """

    def __init__(
        self,
        channels: Sequence[int] = (32, 64, 128),
        bottleneck: int | None = 8,
        norm: str = "batch",
        kernel: int = 3,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        if len(channels) != 3 or min(channels) < 1:
            raise ValueError("three positive channel widths required")
        if bottleneck is not None and bottleneck < 1:
            raise ValueError("bottleneck must be positive or None")
        if kernel < 1 or kernel % 2 == 0 or dilation < 1:
            raise ValueError("expected odd positive kernel and positive dilation")
        if norm not in {"batch", "group", "none"}:
            raise ValueError("unknown normalization")

        def activation(width: int) -> list[nn.Module]:
            if norm == "batch":
                return [nn.BatchNorm2d(width), nn.ReLU()]
            if norm == "group":
                return [nn.GroupNorm(gcd(8, width), width), nn.ReLU()]
            return [nn.ReLU()]

        encoder: list[nn.Module] = []
        decoder: list[nn.Module] = []
        widths = [1, *channels]
        for i, (a, b) in enumerate(zip(widths[:-1], channels, strict=True)):
            encoder += [
                nn.Conv2d(
                    a,
                    b,
                    (kernel, 3),
                    stride=2,
                    padding=(kernel // 2 * dilation, 1),
                    dilation=(dilation, 1),
                    bias=norm == "none",
                ),
                *activation(b),
            ]
            decoder = [
                nn.ConvTranspose2d(b, a, 4, stride=2, padding=1, bias=i == 0 or norm == "none"),
                *(activation(a) if i else []),
                *decoder,
            ]
        if bottleneck is not None:
            encoder += [nn.Conv2d(widths[-1], bottleneck, 1), nn.ReLU()]
            decoder = [nn.Conv2d(bottleneck, widths[-1], 1), nn.ReLU(), *decoder]
        self.encoder = nn.Sequential(*encoder)
        self.decoder = nn.Sequential(*decoder)

    def encode(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.size(1) != 1 or x.size(2) % 8 or x.size(3) % 8:
            raise ValueError("expected [batch,1,mel,time] with dimensions divisible by eight")
        return cast(Tensor, self.encoder(x))

    def decode(self, z: Tensor) -> Tensor:
        return cast(Tensor, self.decoder(z))

    def forward(self, x: Tensor) -> Tensor:
        return self.decode(self.encode(x))

    def extract_residual_map(self, x: Tensor) -> Tensor:
        return x - self.forward(x)

    def anomaly_heatmap(self, x: Tensor) -> Tensor:
        """Patch-level squared residuals before overlap aggregation."""
        return self.extract_residual_map(x).square()

    def reconstruction_error(self, x: Tensor) -> Tensor:
        return self.anomaly_heatmap(x).mean(dim=(1, 2, 3))

    def score_recording(self, x: Tensor) -> Tensor:
        """Mean V2-compatible score on a nonempty stack of complete patches."""
        if x.size(0) == 0:
            raise ValueError("expected at least one patch")
        return self.reconstruction_error(x).mean()

    def profile(self, mel_bins: int = 128, frames: int = 32) -> dict[str, int]:
        """Dense convolution MACs including padded taps, encoder RF before normalization.

        Counts transposed convolution taps per input site. Storage covers
        trainable tensors in FP32, excluding normalization buffers.
        """
        if min(mel_bins, frames) <= 0 or mel_bins % 8 or frames % 8:
            raise ValueError("dimensions must be positive multiples of eight")
        sites = mel_bins * frames
        macs = 0
        frequency = time = jump = 1
        latent = 0
        for block in (self.encoder, self.decoder):
            for layer in block:
                if isinstance(layer, nn.Conv2d):
                    sites //= layer.stride[0] * layer.stride[1]
                    macs += sites * layer.weight.numel()
                    if block is self.encoder:
                        latent = sites * layer.out_channels
                        frequency += jump * (layer.kernel_size[0] - 1) * layer.dilation[0]
                        time += jump * (layer.kernel_size[1] - 1) * layer.dilation[1]
                        jump *= layer.stride[0]
                elif isinstance(layer, nn.ConvTranspose2d):
                    macs += sites * layer.weight.numel()
                    sites *= layer.stride[0] * layer.stride[1]
        parameters = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return dict(
            parameters=parameters,
            macs=macs,
            weight_bytes=parameters * 4,
            latent_values=latent,
            input_values=mel_bins * frames,
            rf_frequency=frequency,
            rf_time=time,
        )
