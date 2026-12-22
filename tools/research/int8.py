"""Static oneDNN 8-bit inference with frozen, source-only min/max observers."""

import argparse
import csv
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from polyphase import rewrite
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.windows import patches
from pulsecheck_ml.models.spatial import SpatialAE
from screen import OUT, feature, roles
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.ao import nn as ao


def folded(net):
    layers = []
    for op in [*net.encoder, *net.decoder]:
        if isinstance(op, nn.BatchNorm2d):
            conv = layers.pop()
            layers.append(
                nn.utils.fuse_conv_bn_eval(conv, op, transpose=isinstance(conv, nn.ConvTranspose2d))
            )
        else:
            layers.append(op)
    return nn.Sequential(*layers).eval()


def quantized(layers, calibration):
    ranges = []
    for layer in [nn.Identity(), *layers]:
        calibration = [layer(x) for x in calibration]
        lo = min(0.0, min(float(x.min()) for x in calibration))
        hi = max(0.0, max(float(x.max()) for x in calibration))
        scale = max(1e-8, (hi - lo) / 255)
        ranges.append((scale, min(255, max(0, round(-lo / scale)))))
    ops = [ao.quantized.Quantize(*ranges[0], torch.quint8)]
    for i, op in enumerate(layers, 1):
        if isinstance(op, nn.PixelShuffle):
            ops.append(op)
            continue
        if isinstance(op, nn.ReLU):
            ops.append(nn.ReLU())
            continue
        if isinstance(op, nn.ConvTranspose2d):
            cls = ao.quantized.ConvTranspose2d
        elif isinstance(op, nn.Conv2d):
            cls = ao.quantized.Conv2d
        else:
            raise TypeError(type(op))
        q = cls(op.in_channels, op.out_channels, op.kernel_size, op.stride, op.padding)
        scale = max(1e-8, float(op.weight.abs().max()) / 127)
        weight = torch.quantize_per_tensor(op.weight, scale, 0, torch.qint8)
        q.set_weight_bias(weight, op.bias)
        q.scale, q.zero_point = ranges[i]
        ops.append(q)
    return nn.Sequential(*ops, ao.quantized.DeQuantize()).eval()


@torch.inference_mode()
def evaluate(key, machine, mode):
    folder = OUT / f"{key}_{machine}_id_04_42"
    run = json.loads((folder / "run.json").read_text())
    cfg = FeatureConfig(**run["features"])
    ck = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    net = SpatialAE(**run["arch"]).eval()
    net.load_state_dict(ck["weights"])

    def batch(path):
        x = (feature(path, cfg) - ck["mu"].numpy()) / ck["sd"].numpy()
        return torch.from_numpy(patches(x)[0])[:, None]

    train, _, test = roles(machine, "id_04")
    if train != run["train"]:
        raise ValueError("Wrong calibration fold")
    inputs = [batch(p) for p in train]
    fp = folded(net)
    torch.testing.assert_close(fp(inputs[0]), net(inputs[0]), rtol=0.0001, atol=0.0001)
    implementation = rewrite(fp) if mode == "polyphase" else fp
    torch.testing.assert_close(implementation(inputs[0]), fp(inputs[0]), rtol=0.0001, atol=0.0001)
    quant = quantized(implementation, inputs)
    buf = io.BytesIO()
    torch.save(quant.state_dict(), buf)
    quant(inputs[0])
    fp(inputs[0])
    scores = []
    times = []
    for path in test:
        x = batch(path)
        t = time.perf_counter()
        a = fp(x)
        u = time.perf_counter()
        b = quant(x)
        times.append([(u - t) * 1000, (time.perf_counter() - u) * 1000])
        scores.append(
            [
                float((x - a).square().mean()),
                float((x - b).square().mean()),
                float((a - b).abs().mean()),
            ]
        )
    a, b, mae = np.array(scores).T
    labels = list(test.values())
    base = roc_auc_score(labels, a)
    np.testing.assert_allclose(
        base, json.loads((folder / "result.json").read_text())["auc"], atol=0.0001
    )
    actual = roc_auc_score(labels, b)
    with (folder / f"int8-{mode}.csv").open("w", newline="") as f:
        csv.writer(f).writerows(
            [["path", "label", "fp32", "int8", "mae"], *zip(test, labels, a, b, mae, strict=True)]
        )
    return [
        key,
        machine,
        base,
        actual,
        base - actual,
        roc_auc_score(labels, b, max_fpr=0.1),
        mae.mean(),
        buf.tell(),
        *np.median(times, axis=0),
    ]


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.quantized.engine = "onednn"
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["native", "polyphase"], default="native")
    mode = parser.parse_args().mode
    rows = []
    for key in ["V3.1", "V2"]:
        for m in ["fan", "pump"]:
            rows.append(evaluate(key, m, mode))
            print(rows[-1])
    with Path(f"experiments/phase-2/int8-{mode}.csv").open("w", newline="") as f:
        csv.writer(f).writerows(
            [
                [
                    "variant",
                    "machine",
                    "fp_auc",
                    "int_auc",
                    "drop",
                    "int_pauc",
                    "output_mae",
                    "state_bytes",
                    "fp_ms",
                    "int_ms",
                ],
                *rows,
            ]
        )
