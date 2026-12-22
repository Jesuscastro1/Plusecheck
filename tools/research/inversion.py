"""Score inversion diagnostics on development data only."""

import numpy as np
import torch
from pulsecheck_dsp.io import load_wav
from pulsecheck_dsp.melspec import log_mel
from pulsecheck_dsp.normalize import normalize
from pulsecheck_dsp.windows import patches
from scipy.stats import spearmanr
from screen import FOLDS, OUT, ROOT, roles
from sklearn.metrics import roc_auc_score
from spectral import DEST, KEYS, SEEDS, UNITS, inputs, load, location, read, save


def jobs(m, t):
    for k in KEYS:
        for seed in SEEDS:
            yield k, seed, "full", location((k, m, t, seed))
    if t == "id_04":
        for k in ("V3.1", "V3.3", "D1"):
            yield k, 42, "screen", OUT / f"{k}_{m}_{t}_42"


def verify(folder, tests):
    rows = read(folder / "scores.csv")
    if len(rows) != len(tests) or {r["path"]: int(r["label"]) for r in rows} != tests:
        raise ValueError("Label mismatch")
    for p, label in tests.items():
        if p.split("/")[3] != ("abnormal" if label else "normal"):
            raise ValueError("Path mismatch")
    scores = np.array([float(r["mean"]) for r in rows])
    if not np.isfinite(scores).all() or scores.min() < 0:
        raise ValueError("Invalid MSE")
    return {r["path"]: float(r["mean"]) for r in rows}


def check_noise(model, cfg, mu, sd, a):
    rng = np.random.default_rng(42)

    def score(x):
        spec = log_mel(normalize(x), cfg)
        b = torch.from_numpy(patches((spec - mu) / sd)[0])[:, None]
        if any(layer.training for layer in model.modules()):
            raise ValueError("Not in eval mode")
        s = float(model.score_recording(b))
        np.testing.assert_allclose(s, float((model(b) - b).square().mean()), rtol=1e-5)
        return s

    return score(a), score(a + rng.normal(0, 0.1, len(a)).astype("f"))


def flatness(a):
    frames = np.lib.stride_tricks.sliding_window_view(normalize(a), 1024)[::512]
    power = np.abs(np.fft.rfft(frames * np.hanning(1025)[:-1]))[:, 2:] ** 2
    power = power.clip(1e-12)
    return np.mean(np.exp(np.log(power).mean(1)) / power.mean(1))


def inspect_scores():
    checks = []
    units = []
    clips = []
    for m, t in UNITS:
        tests = roles(m, t)[2]
        p = next(p for p, y in tests.items() if not y)
        a = load_wav(ROOT / p)[0]
        for _k, _seed, budget, folder in jobs(m, t):
            v = verify(folder, tests)
            clean, noisy = check_noise(*load(folder), a)
            np.testing.assert_allclose(clean, v[p], rtol=1e-4)
            checks.append(
                dict(
                    run=folder.name,
                    budget=budget,
                    path=p,
                    clean=clean,
                    noisy=noisy,
                    higher=noisy > clean,
                    verified_labels=len(v),
                )
            )
    save("sign", checks)
    print("higher", sum(r["higher"] for r in checks), len(checks), flush=True)
    for m, t in UNITS:
        tests = roles(m, t)[2]
        y = np.array(list(tests.values()))
        rms, flat = [], []
        for path, label in tests.items():
            a = load_wav(ROOT / path)[0]
            rms.append(np.sqrt(np.mean(a.astype(float) ** 2)))
            flat.append(flatness(a))
            clips.append(
                dict(machine=m, target=t, path=path, label=label, rms=rms[-1], flatness=flat[-1])
            )
        flat = np.array(flat)
        for k, seed, budget, folder in jobs(m, t):
            v = verify(folder, tests)
            s = np.array([v[p] for p in tests])
            units.append(
                dict(
                    model=k,
                    machine=m,
                    target=t,
                    seed=seed,
                    budget=budget,
                    auc=roc_auc_score(y, s),
                    rms_auc=roc_auc_score(y, rms),
                    rho_rms=spearmanr(s, rms).statistic,
                    inverted=roc_auc_score(y, 1 - s),
                    flat_normal=flat[y == 0].mean(),
                    flat_abnormal=flat[y == 1].mean(),
                    flat_auc=roc_auc_score(y, flat),
                    rho_flat=spearmanr(s, flat).statistic,
                    rho_normal=spearmanr(s[y == 0], flat[y == 0]).statistic,
                    rho_abnormal=spearmanr(s[y == 1], flat[y == 1]).statistic,
                )
            )
        print(m, t, "flatness", flush=True)
    save("units", units)
    save("clips", clips)


def compare_bn():
    summary = []
    predictions = []
    for m, t in UNITS:
        tests = roles(m, t)[2]
        pool = [
            r
            for r in read(FOLDS)
            if r["machine_type"] == m
            and r["target"] == t
            and r["role"] == "enroll"
            and r["draw"] == "0"
            and r["label"] == "normal"
        ]
        paths = [r["path"] for r in sorted(pool, key=lambda r: int(r["rank"]))]
        if len(set(paths)) != 50 or set(paths) & tests.keys():
            raise ValueError("Calibration leakage")
        for k, seed, budget, folder in jobs(m, t):
            if seed != 42 or k not in ("V3.1", "V3.3", "D1"):
                continue
            v = verify(folder, tests)
            raw = np.array([v[p] for p in tests])
            net, cfg, mu, sd = load(folder)
            after = None
            if k == "V3.1":
                layers = [
                    layer for layer in net.modules() if isinstance(layer, torch.nn.BatchNorm2d)
                ]
                if len(layers) != 5:
                    raise ValueError("Unexpected BN count")
                for layer in layers:
                    layer.reset_running_stats()
                    layer.momentum = None
                    layer.train()
                for i in range(0, len(paths), 5):
                    net(inputs(paths[i : i + 5], cfg, mu, sd))
                net.eval()
                if any(layer.training for layer in net.modules()):
                    raise ValueError("Not in eval")
                after = []
                for i in range(0, len(tests), 4):
                    chunk = list(tests)[i : i + 4]
                    x = inputs(chunk, cfg, mu, sd)
                    after.extend(
                        net.reconstruction_error(x).reshape(len(chunk), -1).mean(1).tolist()
                    )
                for p, a, b in zip(tests, raw, after, strict=True):
                    predictions.append(
                        dict(
                            budget=budget,
                            machine=m,
                            target=t,
                            path=p,
                            label=tests[p],
                            before=a,
                            after=b,
                        )
                    )
            labels = list(tests.values())
            summary.append(
                dict(
                    model=k,
                    machine=m,
                    target=t,
                    budget=budget,
                    seed=seed,
                    auc=roc_auc_score(labels, raw),
                    bn_personal=roc_auc_score(labels, after) if after is not None else "",
                )
            )
            print(summary[-1], flush=True)
    save("bn", summary)
    save("bn-predictions", predictions)


def plot():
    import matplotlib.pyplot as plt

    units = read(DEST / "spectral-units.csv")
    stats = read(DEST / "spectral-bn.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained", sharey=True)
    positions = np.arange(len(UNITS))
    labels = [m.title() + " " + t[-2:] for m, t in UNITS]
    for key, label in [("auc", "Score"), ("rms_auc", "RMS"), ("inverted", "1 − score")]:
        values = [
            np.mean(
                [
                    float(r[key])
                    for r in units
                    if r["budget"] == "full"
                    and r["model"] == "V3.1"
                    and (r["machine"], r["target"]) == pair
                ]
            )
            for pair in UNITS
        ]
        axes[0].scatter(positions, values, label=label)
    for key, label in [("auc", "Frozen BN"), ("bn_personal", "Healthy target BN")]:
        axes[1].scatter(
            positions, [float(r[key]) for r in stats if r["budget"] == "full"], label=label
        )
    for ax, title in zip(axes, ["V3.1 · mean of three seeds", "V3.1 · seed 42"], strict=True):
        ax.set(title=title, ylim=(0, 1), ylabel="Recording ROC AUC")
        ax.axhline(0.5, color="grey", ls="--")
        ax.set_xticks(positions, labels, rotation=30)
        ax.legend(loc="lower center", ncol=3, fontsize=8)
    fig.savefig(DEST / "spectral-inversion.png", dpi=150)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    with torch.inference_mode():
        inspect_scores()
        compare_bn()
        plot()
