"""Check integer convolution on exactly representable inputs with a scalar oracle."""

import torch
from polyphase import phases
from torch import nn
from torch.ao import nn as ao


def oracle(x, w, b, stride):
    batch, cin, h, width = x.shape
    cout = w.size(1)
    target = (
        b[None, :, None, None]
        .expand(batch, cout, (h - 1) * stride + 2, (width - 1) * stride + 2)
        .clone()
    )
    for n, c, i, j in x.nonzero().tolist():
        for _k, o, p, q in w[c : c + 1].nonzero().tolist():
            y = i * stride + p - 1
            z = j * stride + q - 1
            if 0 <= y < target.size(2) and 0 <= z < target.size(3):
                target[n, o, y, z] += int(x[n, c, i, j]) * int(w[c, o, p, q])
    return target


def quant(layer):
    cls = (
        ao.quantized.ConvTranspose2d
        if isinstance(layer, nn.ConvTranspose2d)
        else ao.quantized.Conv2d
    )
    q = cls(layer.in_channels, layer.out_channels, layer.kernel_size, layer.stride, layer.padding)
    q.set_weight_bias(torch.quantize_per_tensor(layer.weight, 0.25, 0, torch.qint8), layer.bias)
    q.scale = 0.125
    q.zero_point = 117
    return q


@torch.inference_mode()
def check(cin, cout, stride, channels_last, zero):
    layer = nn.ConvTranspose2d(cin, cout, 4, stride=stride, padding=1)
    w = torch.arange(layer.weight.numel()).reshape_as(layer.weight) % 5 - 2
    b = torch.arange(cout) % 3 - 1
    x = torch.zeros((2, cin, 3, 4), dtype=torch.long)
    x[0, 0, 0, 0] = -1
    x[0, -1, 1, 2] = 2
    x[1, 1, 2, 3] = 3
    expected = oracle(x, w, b, stride) * 0.125
    layer.weight.copy_(w * 0.25)
    layer.bias.copy_(b * 0.125)
    inputs = x * 0.5
    if channels_last:
        inputs = inputs.contiguous(memory_format=torch.channels_last)
    assert torch.equal(layer(inputs), expected)
    qx = torch.quantize_per_tensor(inputs, 0.5, zero, torch.quint8)
    out = quant(layer)(qx).dequantize()
    layer.to(memory_format=torch.channels_last)
    alt = quant(layer)(qx).dequantize()
    if stride == 2:
        conv, shuffle = phases(layer)
        assert torch.equal(shuffle(conv(inputs)), expected)
        corrected = shuffle(quant(conv)(qx)).dequantize()
        assert torch.equal(corrected, expected)
    return (
        int((out != expected).sum()),
        float((out - expected).abs().max()),
        int((alt != expected).sum()),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.quantized.engine = "onednn"
    print(torch.__version__)
    for shape in [(2, 3), (8, 64), (128, 64), (64, 32), (32, 1)]:
        for s in (1, 2):
            for z in (4, 128):
                print(shape, s, z, [check(*shape, s, layout, z) for layout in (False, True)])
