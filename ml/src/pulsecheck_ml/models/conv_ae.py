"""Convolutional autoencoder; each stride-2 stage halves Mel and time dimensions.

`channels` lists encoder widths; the last entry is the bottleneck. Mel bins and
patch frames must be divisible by 2 ** len(channels). The default (8, 4) is the
original 1,021-parameter Phase 1 model.
"""

from collections.abc import Sequence
from typing import cast

from torch import Tensor, nn


class ConvAutoencoder(nn.Module):
    def __init__(self, channels: Sequence[int] = (8, 4)) -> None:
        super().__init__()
        if not channels or any(width < 1 for width in channels):
            raise ValueError("channels must be a non-empty list of positive widths")
        widths = [1, *channels]
        encoder: list[nn.Module] = []
        for inner, outer in zip(widths, widths[1:], strict=False):
            encoder += [nn.Conv2d(inner, outer, 3, stride=2, padding=1), nn.ReLU()]
        decoder: list[nn.Module] = []
        reverse = widths[::-1]
        for inner, outer in zip(reverse, reverse[1:], strict=False):
            decoder += [nn.ConvTranspose2d(inner, outer, 4, stride=2, padding=1), nn.ReLU()]
        self.encoder = nn.Sequential(*encoder)
        self.decoder = nn.Sequential(*decoder[:-1])  # linear output layer

    def forward(self, features: Tensor) -> Tensor:
        return cast(Tensor, self.decoder(self.encoder(features)))
