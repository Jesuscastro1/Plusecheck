"""F6, fixed five-step final-layer adaptation on disjoint healthy target clips."""

import csv
import json
from copy import deepcopy

import numpy as np
import torch
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.windows import patches
from pulsecheck_ml.models.spatial import SpatialAE
from report import DEST, boot, write
from screen import FOLDS, OUT, digest, feature, roles
from sklearn.metrics import roc_auc_score


def healthy_draws(machine, test):
    with FOLDS.open() as f:
        pool = [
            r
            for r in csv.DictReader(f)
            if r["machine_type"] == machine and r["target"] == "id_04" and r["role"] == "enroll"
        ]
    draws = []
    for d in range(5):
        rows = sorted((r for r in pool if r["draw"] == str(d)), key=lambda r: int(r["rank"]))
        paths = [r["path"] for r in rows]
        if (
            len(set(paths)) != 50
            or [int(r["rank"]) for r in rows] != list(range(50))
            or set(paths) & test.keys()
            or any(r["label"] != "normal" or "/id_04/normal/" not in r["path"] for r in rows)
        ):
            raise ValueError("Invalid healthy draw")
        draws.append(paths[:20])
    return draws


def fit(head, cache, paths):
    # Each fit starts from the same source parameters and a new optimizer.
    layer = deepcopy(head).requires_grad_(True)
    optimizer = torch.optim.Adam(layer.parameters(), lr=0.001)
    h, x = [torch.cat(v) for v in zip(*(cache[p] for p in paths), strict=True)]
    for _ in range(5):
        optimizer.zero_grad()
        loss = (layer(h) - x).square().mean()
        loss.backward()
        optimizer.step()
    if torch.equal(layer.weight, head.weight):
        raise ValueError("No decoder weight update")
    return layer.requires_grad_(False)


def run(machine, key):
    folder = OUT / f"{key}_{machine}_id_04_42"
    info = json.loads((folder / "run.json").read_text())
    train, val, test = roles(machine, "id_04")
    if (
        info["train"] != train
        or info["val"] != val
        or info["folds"] != digest(FOLDS.read_bytes())
        or (info["machine"], info["variant"], info["target"], info["seed"])
        != (machine, key, "id_04", 42)
    ):
        raise ValueError("Unexpected source run")
    draws = healthy_draws(machine, test)
    if set(train + val) & set(sum(draws, [])):
        raise ValueError("Target data among source records")
    cfg = FeatureConfig(**info["features"])
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model = SpatialAE(**info["arch"]).eval().requires_grad_(False)
    model.load_state_dict(state["weights"])
    trunk, head = model.decoder[:-1], model.decoder[-1]

    def inputs(path):
        mel = (feature(path, cfg) - state["mu"].numpy()) / state["sd"].numpy()
        x = torch.from_numpy(patches(mel)[0])[:, None]
        return trunk(model.encode(x)), x

    cache = {p: inputs(p) for p in sorted(set(sum(draws, [])))}
    layers = {(0, 0): head}
    for k in (1, 3, 5, 10, 20):
        for d, paths in enumerate(draws):
            layers[k, d] = fit(head, cache, paths[:k])
    del cache
    # Evaluate 26 independent single-output heads as one transposed convolution.
    weights = torch.cat([layer.weight for layer in layers.values()], dim=1)
    bias = torch.cat([layer.bias for layer in layers.values()])
    errors = []
    for p in test:
        h, x = inputs(p)
        y = torch.nn.functional.conv_transpose2d(
            h, weights, bias, stride=head.stride, padding=head.padding
        )
        if not errors:
            for j, layer in enumerate(layers.values()):
                torch.testing.assert_close(y[:, j : j + 1], layer(h), rtol=1e-4, atol=1e-5)
        errors.append((y - x).square().mean((0, 2, 3)).numpy())
    scores = np.stack(errors).T
    with (folder / "scores.csv").open() as f:
        original = {r["path"]: float(r["mean"]) for r in csv.DictReader(f)}
    np.testing.assert_allclose(scores[0], [original[p] for p in test], rtol=1e-4)
    if any(not torch.equal(v, state["weights"][name]) for name, v in model.state_dict().items()):
        raise ValueError("Source model mutated")
    labels = np.array(list(test.values()))
    control = boot(labels, scores[0], 42)
    for (k, d), s in zip(layers, scores, strict=True):
        low, high = np.quantile(boot(labels, s, 42) - control, [0.025, 0.975])
        yield dict(
            machine=machine,
            model=key,
            k=k,
            draw=d,
            auc=roc_auc_score(labels, s),
            pauc=roc_auc_score(labels, s, max_fpr=0.1),
            delta_auc=roc_auc_score(labels, s) - roc_auc_score(labels, scores[0]),
            delta_low=low,
            delta_high=high,
            source_hash=info["hash"],
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = [r for m in ("fan", "pump") for key in ("V2", "V3.1") for r in run(m, key)]
    write("decoder-fit.csv", rows)
    with (DEST / "enrollment.csv").open() as f:
        original = list(csv.DictReader(f))
    for m in ("fan", "pump"):
        for key in ("V2", "V3.1"):
            for k in (0, 1, 3, 5, 10, 20):
                a = np.array(
                    [
                        [r["auc"], r["pauc"]]
                        for r in rows
                        if (r["machine"], r["model"], r["k"]) == (m, key, k)
                    ]
                )
                b = [
                    float(r["auc"])
                    for r in original
                    if (r["machine"], r["variant"], int(r["k"]), r["method"])
                    == (m, key, k, "bias_fit" if k else "mse")
                ]
                print(
                    m,
                    key,
                    k,
                    a.mean(0).round(4),
                    a[:, 0].min().round(4),
                    a[:, 0].max().round(4),
                    np.mean(b).round(4),
                )
