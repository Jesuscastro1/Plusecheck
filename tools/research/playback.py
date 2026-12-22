"""Replay the listen fixtures with common headroom for linear stem evaluation."""

import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from listen import Detector
from pulsecheck_dsp.enhancement import enhance
from pulsecheck_dsp.io import load_wav
from pulsecheck_dsp.playback import healthy_power, peak_band, subtraction
from pulsecheck_ml import localization as loc
from screen import FOLDS, ROOT, roles

LOCAL = Path("ml/artifacts/playback")


def db(y, x):
    return 20 * np.log10(max(np.linalg.norm(y), 1e-12) / max(np.linalg.norm(x), 1e-12))


def evaluate(machine):
    tests = roles(machine, "id_04")[2]
    with FOLDS.open() as f:
        pool = [
            r
            for r in csv.DictReader(f)
            if r["machine_type"] == machine
            and r["target"] == "id_04"
            and r["role"] == "enroll"
            and r["draw"] == "0"
            and r["label"] == "normal"
        ]
    paths = [r["path"] for r in sorted(pool, key=lambda r: int(r["rank"]))[:10]]
    if len(set(paths)) != 10 or set(paths) & tests.keys():
        raise ValueError("Invalid enrollment")
    nets = [Detector(k, machine) for k in ("V2", "V3.1")]
    clips = [load_wav(ROOT / p)[0] for p in paths]
    refs = [healthy_power(clips, d.cfg) for d in nets]
    for j, path in enumerate([p for p, v in tests.items() if not v][:3]):
        clean, sr = load_wav(ROOT / path)
        for kind in ["clean", *loc.KINDS]:
            folder = LOCAL / f"{machine}-{j}-{kind}"
            folder.mkdir(parents=True, exist_ok=True)
            mixed, truth = (
                (clean, None) if kind == "clean" else loc.inject(clean, sr, kind, 42 + j, 10 * j)
            )
            target = mixed - clean
            meta = dict(machine=machine, draw=j, path=path, kind=kind)
            (folder / "truth.json").write_text(
                json.dumps(
                    dict(
                        **meta,
                        truth=truth,
                        negative=kind in ("clean", "nuisance"),
                        references=paths,
                    ),
                    indent=2,
                )
            )
            for key, a in [("clean", clean), ("injection", target), ("combined", mixed)]:
                sf.write(folder / f"{key}.wav", a, sr, subtype="FLOAT")
            scale = 0.125 / max(1.0, *(np.abs(a).max() for a in (mixed, clean, target)))
            tracks = {"original": mixed * scale}
            for net, ref in zip(nets, refs, strict=True):
                h = loc.anomaly_heatmap(net.maps(mixed)[0], net.ref)
                for name, mask in [
                    ("mask", h),
                    ("band", peak_band(h)),
                    ("subtract", subtraction(mixed, ref, net.cfg)),
                ]:
                    output, bg, signal = [
                        enhance(a * scale, mask, net.cfg) for a in (mixed, clean, target)
                    ]
                    np.testing.assert_allclose(output, bg + signal, atol=1e-6)
                    tracks[f"enhanced-{net.name}-{name}"] = output
                    values = dict(
                        **meta,
                        model=net.name,
                        method=name,
                        background_db=db(bg, clean * scale),
                        clipped=int((np.abs(output) >= 1).sum()),
                    )
                    if truth and kind != "nuisance":
                        baseline = target * scale
                        values.update(
                            target_db=db(signal, baseline),
                            gain_db=db(signal, baseline) - values["background_db"],
                            target_sdr_db=db(baseline, signal - baseline),
                            mixture_sdr_db=db(baseline, output - baseline),
                            original_sdr_db=db(target, clean),
                        )
                        outside = np.ones(len(target), dtype=bool)
                        outside[
                            round(sr * truth["start_seconds"]) : round(sr * truth["end_seconds"])
                        ] = False
                        values["spill_db"] = db(signal[outside], signal)
                    yield values
            level = {k: y / np.linalg.norm(y) for k, y in tracks.items()}
            shared = 0.95 / max(np.max(np.abs(y)) for y in level.values())
            for k, y in level.items():
                sf.write(folder / f"matched-{k}.wav", shared * y, sr, subtype="PCM_16")


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = [r for m in ("fan", "pump") for r in evaluate(m)]
    with Path("experiments/phase-2/playback.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, sorted(set().union(*(r.keys() for r in rows))), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), sum(r["clipped"] for r in rows))
    keys = [
        "gain_db",
        "background_db",
        "target_db",
        "target_sdr_db",
        "mixture_sdr_db",
        "original_sdr_db",
        "spill_db",
    ]
    for model in ("V2", "V3.1"):
        for method in ("mask", "band", "subtract"):
            group = [
                r for r in rows if r["model"] == model and r["method"] == method and "gain_db" in r
            ]
            print(
                model,
                method,
                [round(float(np.median([r[k] for r in group])), 2) for k in keys],
                sum(r["gain_db"] > 0 for r in group),
                max(r["spill_db"] for r in group),
            )
