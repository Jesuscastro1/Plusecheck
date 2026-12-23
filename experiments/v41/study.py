"""Development screen on six previously inspected units. No confirmation paths."""

import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import average_precision_score, roc_auc_score

from .cache import DURATIONS, ROOT, UNITS

K = (1, 2, 3, 4, 5, 10, 15)
ALPHAS = (0.01, 0.025, 0.05, 0.1)


def load_features():
    return [dict(np.load(ROOT / (u.replace("/", "_") + ".npz"))) for u in UNITS]


def cutoff(healthy, alpha):
    if not 0 < alpha < 1 or not np.isfinite(healthy).all():
        raise ValueError("Invalid calibration")
    n = int(healthy.size * alpha)
    return float(np.nextafter(float(np.sort(healthy.ravel())[-n - 1]), np.inf))


def assess(y, s, alpha=0.05, category=False, detail=False):
    """One calibration machine contributes one equal-size block per draw."""
    if s.shape[0] != len(y) or not np.isfinite(s).all():
        raise ValueError("Invalid scores")
    auc = []
    ap = []
    draws = []
    matrix = []
    cuts = []
    for i, truth in enumerate(y):
        ids = [j for j in range(len(y)) if i != j and (not category or i // 3 == j // 3)]
        t = cutoff(np.concatenate([s[j][:, y[j] == 0] for j in ids]), alpha)
        cuts.append(t)
        pred = s[i] >= t
        fp = pred[:, truth == 0].mean()
        tp = pred[:, truth == 1].mean()
        matrix.append([fp, 1 - tp])
        d = [roc_auc_score(truth, a) for a in s[i]]
        draws.append(float(np.std(d)))
        auc.append(np.mean(d))
        ap.append(np.mean([average_precision_score(truth, a) for a in s[i]]))
    fpr, fnr = np.mean(matrix, axis=0)
    out = dict(
        auc=float(np.mean(auc)),
        worst=float(min(auc)),
        ap=float(np.mean(ap)),
        fpr=float(fpr),
        fnr=float(fnr),
        draw_sd=float(np.mean(draws)),
        per_unit_auc=np.array(auc).tolist(),
    )
    if detail:
        out.update(thresholds=cuts, errors=np.array(matrix).tolist())
    return out


def dist(x, refs):
    return abs(x - np.median(refs, axis=0)).mean(axis=1)


def adaptive(r):
    for k in (3, 4):
        if np.max(dist(r[:k], r[:k])) < 1.5:
            return k
    return 5


def methods(b, idx):
    e = b["10_envelope"].astype(float)
    w = b["10_welch"].astype(float)
    r = e[idx]
    x = e[:208]
    med = np.median(r, axis=0)
    delta = x - med
    gain = np.median(delta, axis=1)
    raw = abs(delta).mean(axis=1)
    shape = abs(delta - gain[:, None]).mean(axis=1)
    spectral = cdist(w[:208], w[idx], "cityblock").min(axis=1) / w.shape[1]
    level = b["10_level"]
    vr = dist(r, r)
    sk = b["10_sk"]
    tr = b["10_transient"]
    st = b["10_state"]
    nearest_state = cdist(st[:208], st[idx], "cityblock").argmin(axis=1)
    mad = np.maximum(1.0, 1.4826 * np.median(abs(r - med), axis=0))
    # Candidate fixed before inspecting outcomes. No query-fit scaling.
    return dict(
        M0=raw,
        M1=(abs(delta) / mad).mean(axis=1),
        M2=raw.copy(),
        M3=shape,
        M4=dist(x, r[: adaptive(r)]),
        M5=abs(x - r[nearest_state]).mean(axis=1),
        M6=0.5 * (raw + spectral),
        M7=raw + 0.1 * dist(sk[:208], sk[idx]),
        M8=raw + 0.1 * dist(tr[:208], tr[idx]),
        M9=np.sqrt(np.mean(((x - r.mean(axis=0)) / np.sqrt(1 + r.var(axis=0))) ** 2, axis=1)),
        M10=dist(x - level[:208, None], r - level[idx, None]),
        M11=raw.copy(),
        M12=0.5 * (raw + spectral) - 0.5 * np.median(vr),
        mean=abs(x - r.mean(axis=0)).mean(axis=1),
        trimmed=abs(x - np.sort(r, axis=0)[1:-1].mean(axis=0)).mean(axis=1),
        cosine=cdist(x, r.mean(axis=0, keepdims=True), "cosine").ravel(),
        nearest=cdist(x, r, "cityblock").min(axis=1) / x.shape[1],
        no_envelope=spectral - 0.5 * np.median(vr),
        no_welch=raw - 0.5 * np.median(vr),
        personal=raw / max(1, np.median(vr)),
        hierarchy=raw - 0.5 * np.median(vr),
    )


def run():
    start = time.perf_counter()
    data = load_features()
    y = np.array([b["labels"] for b in data])
    if not np.all(y.sum(axis=1) == 100):
        raise ValueError("Expected matched class counts")
    scores = {}
    counts = []
    for b in data:
        for bank in b["banks"]:
            idx = bank[:5]
            counts.append(adaptive(b["10_envelope"][idx]))
            for method, v in methods(b, idx).items():
                scores.setdefault(method, []).append(v)
    scores = {k: np.stack(v).reshape(6, 5, 208) for k, v in scores.items()}
    np.savez(ROOT / "scores.npz", y=y, **scores)
    with (ROOT / "candidate.jsonl").open("w") as f:
        for i, b in enumerate(data):
            for d, idx in enumerate(b["banks"]):
                refs = b["paths"][idx[:5]].tolist()
                for j, label in enumerate(y[i]):
                    f.write(
                        json.dumps(
                            dict(
                                machine=UNITS[i],
                                draw=d,
                                query=str(b["paths"][j]),
                                refs=refs,
                                label=int(label),
                                rejected=False,
                                score=float(scores["M12"][i, d, j]),
                            )
                        )
                        + "\n"
                    )
    ablation = {
        name: assess(y, s, category=name == "M11", detail=True) for name, s in scores.items()
    }
    grid = {}
    for sec in DURATIONS:
        for k in K:
            v = np.array(
                [
                    [
                        dist(
                            b[f"{sec}_envelope"][:208].astype(float),
                            b[f"{sec}_envelope"][idx[:k]].astype(float),
                        )
                        for idx in b["banks"]
                    ]
                    for b in data
                ]
            )
            grid[f"{sec}s_{k}"] = assess(y, v)
    perturb = {}
    for fraction in (0, 0.1, 0.2, 0.4):
        batch = []
        for b in data:
            for bank in b["banks"]:
                r = b["10_envelope"][bank[:10]].astype(float)
                # Local distortion of modulation bins, never borrow query faults.
                r[: int(10 * fraction), 8:40] += 18.0
                batch.append(dist(b["10_envelope"][:208], r))
        perturb[str(fraction)] = assess(y, np.array(batch).reshape(6, 5, 208))
    limits = {}
    for name in ("M0", "M11", "personal", "hierarchy", "M12"):
        limits[name] = {str(a): assess(y, scores[name], a, category=name == "M11") for a in ALPHAS}
    repeated = {}
    for name in ("M0", "M12"):
        replays = []
        for b in data:
            pool = np.unique(b["banks"])
            replays.append(
                [
                    methods(b, np.random.default_rng(seed).choice(pool, 5, replace=False))[name]
                    for seed in range(4100, 4130)
                ]
            )
        repeated[name] = assess(y, np.array(replays))
    result = dict(
        commit="12878d1",
        command="uv run python -m experiments.v41.study",
        units=UNITS,
        adaptive_counts=counts,
        mean_count=np.mean(counts),
        enrollment=grid,
        contamination=perturb,
        ablation=ablation,
        calibration=limits,
        resampling=repeated,
        seconds=time.perf_counter() - start,
    )
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print({k: round(v["auc"], 4) for k, v in ablation.items()}, result["mean_count"])


if __name__ == "__main__":
    run()
