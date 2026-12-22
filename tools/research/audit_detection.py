"""Recording metrics for all archived development runs. No fitting or model selection."""

import csv
import json
from functools import lru_cache

import numpy as np
import torch
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.io import load_wav
from pulsecheck_dsp.windows import patches
from pulsecheck_ml.models.spatial import SpatialAE
from report import boot, write
from scipy.stats import spearmanr
from screen import OUT, REG, ROOT, feature, roles
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


@lru_cache(maxsize=1500)
def rms(path):
    audio, _ = load_wav(ROOT / path)
    return float(audio.std(dtype=np.float64))


@torch.inference_mode()
def threshold(folder, run):
    cfg = FeatureConfig(**run["features"])
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    net = SpatialAE(**run["arch"]).eval()
    net.load_state_dict(state["weights"])
    scores = []
    for path in run["val"]:
        m = (feature(path, cfg) - state["mu"].numpy()) / state["sd"].numpy()
        b = torch.from_numpy(patches(m)[0])[:, None]
        scores.append(float((net(b) - b).square().mean()))
    return np.quantile(scores, 0.95, method="higher")


def analyze(folder):
    run = json.loads((folder / "run.json").read_text())
    m, t = run["machine"], run.get("target", "id_04")
    test = roles(m, t)[2]
    with (folder / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    if (
        len(rows) != 208
        or {r["path"]: int(r["label"]) for r in rows} != test
        or set(run["val"] + run["train"]) & test.keys()
    ):
        raise ValueError("Recording mismatch")
    cutoff = threshold(folder, run)
    lookup = {r["path"]: float(r["mean"]) for r in rows}
    s = np.array([lookup[p] for p in sorted(test)])
    y = np.array([test[p] for p in sorted(test)])
    level = np.array([rms(p) for p in sorted(test)])
    auc = roc_auc_score(y, s)
    np.testing.assert_allclose(auc, json.loads((folder / "result.json").read_text())["auc"])
    fpr, recall, _ = roc_curve(y, s, drop_intermediate=False)
    metric = dict(
        budget=folder.parent.name,
        model=run["variant"],
        machine=m,
        target=t,
        seed=run["seed"],
        auc=auc,
        pauc=roc_auc_score(y, s, max_fpr=0.1),
        ap=average_precision_score(y, s),
        rms_rho=spearmanr(level, s).statistic,
        cutoff=cutoff,
        fpr=(s[y == 0] > cutoff).mean(),
        fnr=(s[y == 1] <= cutoff).mean(),
    )
    for cap in (1, 5, 10):
        metric[f"recall_at_{cap}pct"] = recall[fpr <= cap / 100].max()
    for i, name in enumerate(("normal", "abnormal")):
        v = s[y == i]
        metric[name + "_mean"] = v.mean()
        metric[name + "_sd"] = v.std(ddof=1)
        metric[name + "_rms_rho"] = spearmanr(level[y == i], v).statistic
    dist = boot(y, s, 42)
    metric["auc_low"], metric["auc_high"] = np.quantile(dist, [0.025, 0.975])
    return metric, dist


def main():
    raw = {}
    for root in (OUT, OUT.parent / "full-source"):
        for result in sorted(root.glob("*/result.json")):
            metric, dist = analyze(result.parent)
            key = tuple(metric[k] for k in ("budget", "machine", "target", "seed", "model"))
            raw[key] = metric, dist
    for (*prefix, key), (row, dist) in raw.items():
        control = REG[key][0] or "V2"
        if key == "V3.1" or (*prefix, control) not in raw:
            control = "V2"
        ref, samples = raw[(*prefix, control)]
        row["control"] = control
        for name in ("auc", "ap", "fpr", "fnr", "recall_at_10pct"):
            row["delta_" + name] = row[name] - ref[name]
        row["delta_low"], row["delta_high"] = np.quantile(dist - samples, [0.025, 0.975])
    write("audit-detection.csv", [r for r, _ in raw.values()])
    summary = []
    for budget, model in sorted({(k[0], k[-1]) for k in raw}):
        units = sorted({k[1:3] for k in raw if k[0] == budget and k[-1] == model})
        seeds = sorted({k[3] for k in raw if k[0] == budget and k[-1] == model})
        values = np.array(
            [[raw[budget, m, t, s, model][0]["auc"] for m, t in units] for s in seeds]
        )

        def sd(v):
            return v.std(ddof=1) if len(v) > 1 else ""

        for unit, v in zip(
            ["_".join(u) for u in units] + ["macro", "worst"],
            [*values.T, values.mean(1), values.min(1)],
            strict=True,
        ):
            summary.append(
                dict(
                    budget=budget,
                    model=model,
                    unit=unit,
                    n_seeds=len(seeds),
                    auc_mean=v.mean(),
                    auc_seed_sd=sd(v),
                )
            )
    write("audit-seeds.csv", summary)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    main()
