"""Replay id_04 on CPU with disjoint, frozen healthy enrollment draws."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.windows import patches
from pulsecheck_ml.models.spatial import SpatialAE
from scipy.spatial.distance import cdist
from screen import FOLDS, OUT, feature, roles
from sklearn.metrics import roc_auc_score


def distances(x, ref):
    euclidean = cdist(x, ref)
    values = {
        "nn": euclidean.min(1),
        "cosine": cdist(x, ref, "cosine").min(1),
        "knn": np.sort(euclidean)[:, :3].mean(1),
        "median": np.abs(x - np.median(ref, 0)).mean(1),
    }
    if len(ref) >= 5:
        var = ref.var(0)
        denom = var + max(var.mean() * 0.1, 1e-7)
        values["diag"] = np.sqrt(((x - ref.mean(0)) ** 2 / denom).mean(1))
    return values


@torch.inference_mode()
def measure(key, machine):
    path = OUT / f"{key}_{machine}_id_04_42"
    settings = json.loads((path / "run.json").read_text())
    state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    model = SpatialAE(**settings["arch"]).eval()
    model.load_state_dict(state["weights"])
    cfg = FeatureConfig(**settings["features"])
    train, val, test = roles(machine, "id_04")
    with FOLDS.open() as f:
        pool = [
            r
            for r in csv.DictReader(f)
            if r["target"] == "id_04" and r["machine_type"] == machine and r["role"] == "enroll"
        ]
    draws = [
        [r["path"] for r in sorted(pool, key=lambda r: int(r["rank"])) if r["draw"] == str(i)]
        for i in range(5)
    ]
    paths = list(test) + val + train + sorted({p for draw in draws for p in draw})
    if (
        len(set(paths)) != len(paths)
        or any(len(set(d)) < 20 for d in draws)
        or any(r["label"] != "normal" for r in pool)
    ):
        raise ValueError("Invalid enrollment split")
    rows = []
    for p in paths:
        x = (feature(p, cfg) - state["mu"].numpy()) / state["sd"].numpy()
        b = torch.from_numpy(patches(x)[0])[:, None]
        z = model.encode(b)
        err = b - model.decode(z)
        rows.append(
            [
                float(err.square().mean()),
                float(err.mean()),
                z.mean((0, 3)).flatten().numpy(),
                x.mean(1),
            ]
        )
    mse, bias, z, spec = [np.stack(col) for col in zip(*rows, strict=True)]
    labels = list(test.values())
    n = len(test)
    with (path / "scores.csv").open() as f:
        expected = {r["path"]: float(r["mean"]) for r in csv.DictReader(f)}
    np.testing.assert_allclose(mse[:n], [expected[p] for p in test], rtol=1e-4)
    for k in (0, 1, 3, 5, 10, 20):
        for draw, refs in enumerate(draws if k else [train]):
            ids = [paths.index(p) for p in (refs[:k] if k else train)]
            methods = {"mse": mse} if not k else {}
            for name, features in (("latent", z), ("spectral", spec)):
                for method, score in distances(features, features[ids]).items():
                    methods[f"{name}_{method}"] = score
            if k:
                offset = bias[ids].mean()
                methods["bias_fit"] = mse - 2 * offset * bias + offset**2

                def standard(v):
                    control = v[n : n + len(val)]
                    return (v - control.mean()) / max(control.std(), 1e-8)

                methods["fusion"] = (standard(mse) + standard(methods["latent_knn"])) / 2
            for name, score in methods.items():
                yield [
                    key,
                    machine,
                    k,
                    draw,
                    name,
                    roc_auc_score(labels, score[:n]),
                    roc_auc_score(labels, score[:n], max_fpr=0.1),
                    len(ids) * (spec if name.startswith("spectral") else z).shape[1] * 4
                    if name not in ("mse", "bias_fit")
                    else int(bool(k)) * 4,
                ]
                with (OUT / "enrollment_predictions.csv").open("a", newline="") as f:
                    csv.writer(f).writerows(
                        [key, machine, k, draw, name, p, test[p], s]
                        for p, s in zip(test, score[:n], strict=True)
                    )


def paired():
    """Stratified clip resampling, paired across draws and scores."""
    groups = {}
    with (OUT / "enrollment_predictions.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = row["variant"], row["machine"]
            group = groups.setdefault(key, {})
            method = row["method"], int(row["k"]), int(row["draw"])
            group.setdefault(method, {})[row["path"]] = int(row["label"]), float(row["score"])
    with Path("experiments/phase-2/enrollment-paired.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("variant machine method k mean_auc min_auc max_auc delta low high".split())
        for key, group in groups.items():
            ref = group["mse", 0, 0]
            pos = [p for p in ref if ref[p][0]]
            neg = [p for p in ref if not ref[p][0]]
            rng = np.random.default_rng(42)

            def weights(n, rng=rng):
                return rng.multinomial(n, np.full(n, 1 / n), size=2000) / n

            a, b = weights(len(pos)), weights(len(neg))
            tables = {}
            for (method, k, _draw), scores in group.items():
                diff = np.subtract.outer([scores[p][1] for p in pos], [scores[p][1] for p in neg])
                tables.setdefault((method, k), []).append((diff > 0) + 0.5 * (diff == 0))
            for (method, k), maps in tables.items():
                auc = np.mean(maps, axis=(1, 2))
                delta = np.mean(maps, axis=0) - tables["mse", 0][0]
                bounds = np.quantile(((a @ delta) * b).sum(1), [0.025, 0.975])
                writer.writerow(
                    [*key, method, k, auc.mean(), auc.min(), auc.max(), delta.mean(), *bounds]
                )


if __name__ == "__main__":
    torch.set_num_threads(1)
    dest = Path("experiments/phase-2/enrollment.csv")
    with (OUT / "enrollment_predictions.csv").open("w", newline="") as f:
        csv.writer(f).writerow("variant machine k draw method path label score".split())
    with dest.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("variant machine k draw method auc pauc reference_bytes".split())
        for key in ("V2", "V3.1"):
            for machine in ("fan", "pump"):
                writer.writerows(measure(key, machine))
                f.flush()
                print(key, machine, flush=True)
    paired()
