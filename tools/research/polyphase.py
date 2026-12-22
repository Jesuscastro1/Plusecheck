"""Express stride-two 4x4 transpose as four phases of a 3x3 convolution."""

import torch
from torch import nn


def phases(layer):
    if (
        layer.kernel_size != (4, 4)
        or layer.stride != (2, 2)
        or layer.padding != (1, 1)
        or layer.dilation != (1, 1)
        or layer.groups != 1
        or layer.output_padding != (0, 0)
    ):
        raise ValueError("Unsupported transpose geometry")
    out = nn.Conv2d(
        layer.in_channels, 4 * layer.out_channels, 3, padding=1, bias=layer.bias is not None
    )
    with torch.no_grad():
        out.weight.zero_()
        for i in range(4):
            for j in range(4):
                row, col = (i - 1) % 2, (j - 1) % 2
                out.weight[
                    2 * row + col :: 4, :, 1 + (1 + row - i) // 2, 1 + (1 + col - j) // 2
                ].copy_(layer.weight[:, :, i, j].T)
        if layer.bias is not None:
            out.bias.copy_(layer.bias.repeat_interleave(4))
    return [out, nn.PixelShuffle(2)]


def rewrite(layers):
    return nn.Sequential(
        *(
            m
            for layer in layers
            for m in (phases(layer) if isinstance(layer, nn.ConvTranspose2d) else [layer])
        )
    ).eval()
