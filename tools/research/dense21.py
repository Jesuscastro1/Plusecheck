"""Phase 2.1 dense models and fixed-clip CPU/ONNX deployment probes."""

import argparse
import csv
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from pulsecheck_ml.models.spatial import SpatialAE
from torch import nn

# Mel bins, context, bottleneck width, internal normalization.
SPECS = {
    "DN1": (64, 5, 8, "batch"),
    "DN2": (128, 5, 8, "batch"),
    "DN3-11": (64, 11, 8, "batch"),
    "DN3-32": (64, 32, 8, "batch"),
    "DN4-4": (64, 5, 4, "batch"),
    "DN4-16": (64, 5, 16, "batch"),
    "DN4-32": (64, 5, 32, "batch"),
    "DN5-8": (64, 32, 8, "hybrid"),
    "DN5-16": (64, 32, 16, "hybrid"),
    "DN5-32": (64, 32, 32, "hybrid"),
    "DN6-layer": (64, 5, 8, "layer"),
    "DN6-none": (64, 5, 8, "none"),
}
RUNS = Path("ml/artifacts/corrections/runs")
DEST = Path("experiments/phase-2.1")


class DenseAE(nn.Module):
    def __init__(self, bins, context, width, norm, hidden=128):
        super().__init__()
        self.shape = (1, bins, context)
        size = bins * context
        if norm == "hybrid":
            v2 = SpatialAE(channels=(32, 64, 8), norm="none", bottleneck=None)
            self.encoder = nn.Sequential(v2.encoder, nn.Flatten(), nn.Linear(256, width), nn.ReLU())
            self.decoder = nn.Sequential(
                nn.Linear(width, 256), nn.ReLU(), nn.Unflatten(1, (8, 8, 4)), v2.decoder
            )
            return

        def blocks(widths):
            layers = []
            for a, b in zip(widths, widths[1:], strict=False):
                layers.append(nn.Linear(a, b))
                if norm == "batch":
                    layers.append(nn.BatchNorm1d(b))
                elif norm == "layer":
                    layers.append(nn.LayerNorm(b))
                layers.append(nn.ReLU())
            return layers

        self.encoder = nn.Sequential(
            nn.Flatten(), *blocks([size, hidden, hidden, hidden, hidden, width])
        )
        self.decoder = nn.Sequential(
            *blocks([width, hidden, hidden, hidden, hidden]),
            nn.Linear(hidden, size),
            nn.Unflatten(1, self.shape),
        )

    def encode(self, x):
        if not torch.jit.is_tracing() and tuple(x.shape[1:]) != self.shape:
            raise ValueError(f"Expected [N,{self.shape}]")
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        return self.decode(self.encode(x))


def dense(key):
    if key not in SPECS:
        raise ValueError(f"Unknown dense model {key}")
    bins, context, width, norm = SPECS[key]
    return DenseAE(bins, context, width, norm), context, 16 if norm == "hybrid" else 1


def build(key):
    if key == "V2":
        return SpatialAE(channels=(32, 64, 8), norm="none", bottleneck=None), 32, 16
    if key == "V3.1":
        return SpatialAE(), 32, 16
    return dense(key)


@torch.inference_mode()
def counts(model, example):
    """Logical dense MACs, counting padded taps and transposed-conv input sites."""
    macs = 0

    def count(module, inputs, output):
        nonlocal macs
        if isinstance(module, nn.Linear):
            macs += module.weight.numel()
        elif isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
            sites = inputs[0] if isinstance(module, nn.ConvTranspose2d) else output
            macs += module.weight.numel() * sites.size(-1) * sites.size(-2)

    model.eval()
    latent = model.encode(example[:1]).numel()
    hooks = [m.register_forward_hook(count) for m in model.modules()]
    try:
        if model(example[:1]).shape != example[:1].shape:
            raise ValueError("Invalid reconstruction geometry")
    finally:
        for h in hooks:
            h.remove()
    return dict(
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        weight_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
        latent_values=latent,
        macs_per_window=macs,
        macs_per_clip=macs * len(example),
    )


def measure(fn):
    for _ in range(3):
        fn()
    times = []
    for _ in range(20):
        start = time.perf_counter_ns()
        fn()
        times.append((time.perf_counter_ns() - start) / 1e6)
    return float(np.median(times)), float(np.percentile(times, 95))


@torch.inference_mode()
def probe(key, trained=False):
    import onnx
    import onnxruntime as ort

    torch.manual_seed(42)
    model, context, hop = build(key)
    bins = 128 if key in ("DN2", "V3.1") else 64
    source = "example"
    checkpoint = ""
    if trained:
        path = RUNS / f"{key}_fan_id_00_42" / "best.pt"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["weights"])
        source = "fan_id_00_42"
        checkpoint = hashlib.sha256(path.read_bytes()).hexdigest()
    model.eval()
    # One ten-second standardized feature fixture. Tail alignment does not affect geometry.
    x = torch.randn(bins, 311, generator=torch.Generator().manual_seed(1234))
    starts = list(range(0, 312 - context, hop))
    if starts[-1] + context < 311:
        starts.append(311 - context)
    batch = torch.stack([x[:, i : i + context] for i in starts])[:, None].contiguous()
    profile = counts(model, batch)
    out = Path(".cache/exports/dense21") / source / f"{key}.onnx"
    out.parent.mkdir(exist_ok=True, parents=True)
    torch.onnx.export(
        model,
        (batch,),
        out,
        dynamo=False,
        opset_version=17,
        input_names=["mel"],
        output_names=["reconstruction"],
    )
    onnx.checker.check_model(str(out))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(out), opts, providers=["CPUExecutionProvider"])
    feed = {"mel": batch.numpy()}
    expected = model(batch).numpy()
    actual = session.run(None, feed)[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    median, p95 = measure(lambda: model(batch))
    ort_med, ort_p95 = measure(lambda: session.run(None, feed))
    return dict(
        key=key,
        source=source,
        sha256=checkpoint,
        bins=bins,
        context=context,
        hop=hop,
        windows=len(batch),
        **profile,
        onnx_bytes=out.stat().st_size,
        max_abs_error=float(abs(actual - expected).max()),
        torch_ms=median,
        torch_p95_ms=p95,
        ort_ms=ort_med,
        ort_p95_ms=ort_p95,
        torch_version=str(torch.__version__),
        ort_version=ort.__version__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trained", action="store_true", help="Require selected trained checkpoints"
    )
    parser.add_argument("keys", nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    keys = args.keys or [*SPECS, "V2", "V3.1"]
    rows = [probe(k, args.trained) for k in keys]
    label = "trained" if args.trained else "example"
    if args.keys:
        label += "-" + "-".join(keys)
    DEST.mkdir(exist_ok=True, parents=True)
    with (DEST / f"dense-{label}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
