"""Export fixed 19-patch sessions and compare against full-source FP32 weights."""

import csv
import json
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import onnx
import onnxruntime as ort
import torch
from full_source import ROOT, fold
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.windows import patches
from pulsecheck_ml.models.spatial import SpatialAE
from screen import feature
from sklearn.metrics import roc_auc_score

CACHE = Path(".cache/exports/models")


@torch.inference_mode()
def evaluate(variant, machine):
    folder = ROOT / f"{variant}_{machine}_id_04_42"
    run = json.loads((folder / "run.json").read_text())
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    cfg = FeatureConfig(**run["features"])
    net = SpatialAE(**run["arch"]).eval()
    net.load_state_dict(state["weights"])
    train, val, tests = fold(machine)
    assert train == run["train"] and val == run["val"]

    def prepare(p):
        z = (feature(p, cfg) - state["mu"].numpy()) / state["sd"].numpy()
        return torch.from_numpy(patches(z)[0])[:, None].contiguous()

    warm = prepare(val[0])
    assert warm.shape == (19, 1, cfg.n_mels, 32)
    for precision in ("fp32", "fp16"):
        path = CACHE / f"{variant}-{machine}-{precision}.onnx"
        src = net if precision == "fp32" else SpatialAE(**run["arch"]).eval()
        if precision == "fp16":
            src.load_state_dict(net.state_dict())
            src.half()
        dummy = warm.to(next(src.parameters()).dtype)
        torch.onnx.export(
            src,
            (dummy,),
            path,
            dynamo=False,
            opset_version=17,
            input_names=["mel"],
            output_names=["reconstruction"],
        )
        onnx.checker.check_model(str(path))
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.log_severity_level = 3
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        for _ in range(3):
            session.run(None, {"mel": dummy.numpy()})
        if precision == "fp32":
            warm.numpy().tofile(path.with_suffix(".input"))
            net(warm).numpy().tofile(path.with_suffix(".output"))
        errors = []
        times = []
        scores = []
        for p in tests:
            x = prepare(p)
            data = x.to(dummy.dtype).numpy()
            t = time.perf_counter()
            prediction = session.run(None, {"mel": data})[0]
            times.append((time.perf_counter() - t) * 1000)
            output = torch.from_numpy(prediction).float()
            expected = net(x)
            diff = (expected - output).abs()
            errors.append([float(diff.max()), float(diff.mean())])
            scores.append(
                [float((x - expected).square().mean()), float((x - output).square().mean())]
            )
        base, actual = [roc_auc_score(list(tests.values()), s) for s in np.transpose(scores)]
        assert abs(base - json.loads((folder / "result.json").read_text())["auc"]) < 0.0002
        maximum, mean = np.transpose(errors)
        row = dict(
            model=variant,
            machine=machine,
            precision=precision,
            onnx_bytes=path.stat().st_size,
            auc=base,
            export_auc=actual,
            drop=base - actual,
            peak_abs=maximum.max(),
            mae=mean.mean(),
            median_ms=np.median(times),
            p95_ms=np.percentile(times, 95),
        )
        print(row, flush=True)
        yield row


if __name__ == "__main__":
    torch.set_num_threads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = [r for model in ("V2", "V3.1") for m in ("fan", "pump") for r in evaluate(model, m)]
    with Path("experiments/phase-2/export.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
