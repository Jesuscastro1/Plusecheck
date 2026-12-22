"""Traceable paired development examples. Run from repository root after audit_detection."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import soundfile as sf
import torch
from listen import Detector
from pulsecheck_dsp.enhancement import enhance, segment
from pulsecheck_dsp.io import load_wav
from pulsecheck_dsp.melspec import mel_centers
from pulsecheck_dsp.playback import peak_band
from pulsecheck_dsp.windows import patches
from pulsecheck_ml import localization as loc
from screen import OUT, ROOT, digest, roles

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.image import imread

BASE = Path("ml/artifacts/examples")
AUDIT = Path("experiments/phase-2/audit-detection.csv")
SPLITS = Path("ml/data/manifests/splits.csv")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def draw(dest, a, sr, d, x, y, res, h, ev):
    cfg = d.cfg
    seconds = (np.arange(h.shape[1]) + 0.5) * cfg.hop / sr + cfg.n_fft / (2 * sr) - cfg.hop / sr
    times = np.arange(h.shape[1] + 1) * cfg.hop / sr + (cfg.n_fft - cfg.hop) / (2 * sr)
    edges = mel_centers(cfg)
    hz = (edges[1:] + edges[:-1]) / 2
    fig, axes = plt.subplots(4, 1, figsize=(9, 9), layout="constrained", sharex=True)
    for ax, data, name, lo, hi in zip(
        axes,
        [x, y, res, h],
        [
            "Original log power",
            "Reconstruction log power",
            "Squared standardized error",
            "Healthy reference · positive z",
        ],
        [-23, -23, 0, 0],
        [4, 4, 8, 32],
        strict=True,
    ):
        im = ax.pcolormesh(times, hz, data, vmin=lo, vmax=hi, cmap="magma")
        fig.colorbar(im, ax=ax)
        ax.set(title=name, ylabel="Frequency (Hz)")
    for e in ev:
        axes[-1].add_patch(
            plt.Rectangle(
                (e["start_seconds"], e["frequency_low_hz"]),
                e["duration_seconds"],
                e["frequency_high_hz"] - e["frequency_low_hz"],
                fill=False,
                color="cyan",
                lw=0.9,
            )
        )
    axes[-1].set(xlabel="Seconds", xlim=(0, 10))
    fig.savefig(dest / "residual_heatmap.png", dpi=115)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(9, 6), layout="constrained")
    blocks = a.reshape(-1, 80)
    axes[0].fill_between(np.arange(len(blocks)) * 80 / sr, blocks.min(1), blocks.max(1))
    axes[0].set(ylabel="Amplitude", xlabel="Seconds", xlim=(0, 10))
    axes[1].plot(seconds, h.max(0))
    axes[1].axhline(d.threshold, ls="--", color="darkred")
    axes[1].set(ylabel="Peak z", xlabel="Seconds", xlim=(0, 10))
    for e in ev:
        for ax in axes[:2]:
            ax.axvspan(e["start_seconds"], e["end_seconds"], alpha=0.25, color="orange")
    axes[2].plot(edges[1:-1], h.max(1))
    axes[2].set(ylabel="Peak z", xlabel="Frequency (Hz)")
    fig.savefig(dest / "anomaly_timeline.png", dpi=115)
    plt.close(fig)


def checksum(path):
    return digest(path.read_bytes())


@torch.inference_mode()
def build(machine):
    source = {
        r["path"]: r
        for r in read(SPLITS)
        if r["machine_type"] == machine
        and r["machine_id"] in ("id_00", "id_04")
        and r["split"] == "test_seen"
    }
    train, val, tests = roles(machine, "id_04")
    detectors = {name: Detector(name, machine) for name in ("V2", "V3.1")}
    runs = {name: OUT / f"{name}_{machine}_id_04_42" for name in detectors}
    cutoffs = {
        r["model"]: float(r["cutoff"])
        for r in read(AUDIT)
        if r["seed"] == "42"
        and r["target"] == "id_04"
        and r["budget"] == "screen"
        and r["machine"] == machine
    }
    scores = {
        k: {r["path"]: float(r["mean"]) for r in read(folder / "scores.csv")}
        for k, folder in runs.items()
    }
    selected = {}
    for label in ("normal", "abnormal"):
        for role, unit in [("seen", "id_00"), ("unseen", "id_04")]:
            selected[f"{role}-{label}"] = next(
                p
                for p in sorted(source)
                if source[p]["label"] == label
                and source[p]["machine_id"] == unit
                and p not in train + val
                and (role == "seen" or p in tests)
            )
    for category, label in [("false-positive", 0), ("false-negative", 1)]:
        selected[category] = next(
            p
            for p in sorted(tests)
            if tests[p] == label
            and (scores["V2"][p] > cutoffs["V2"]) != bool(label)
            and p not in selected.values()
        )
    selected["injection"] = selected["unseen-normal"]
    for category, p in selected.items():
        if checksum(ROOT / p) != source[p]["source_sha256"]:
            raise ValueError("Source checksum mismatch")
        a, sr = load_wav(ROOT / p)
        truth = None
        if category == "injection":
            a, truth = loc.inject(a, sr, "tone", 43, 10)
            truth["kind"] = "tone"
        for name, d in detectors.items():
            dest = BASE / machine / category / name
            dest.mkdir(parents=True, exist_ok=True)
            res, x, y = d.maps(a)
            h = loc.anomaly_heatmap(res, d.ref)
            ev = loc.events(h, d.cfg, len(a) / sr, threshold=d.threshold)
            b = torch.from_numpy(patches((x - d.mu) / d.sd)[0])[:, None]
            score = float((d.net(b) - b).square().mean())
            if p in tests and not truth:
                np.testing.assert_allclose(score, scores[name][p], rtol=1e-4)
            draw(dest, a, sr, d, x, y, res, h, ev)
            sf.write(dest / "original.wav", a, sr, subtype="FLOAT")
            boosted = enhance(a, h, d.cfg)
            tracks = {
                "matched_original": a,
                "enhanced_anomaly": boosted,
                "frequency_focused": enhance(a, peak_band(h), d.cfg),
                "boosted": enhance(a, h, d.cfg, 0.9),
            }
            norm = {k: v / np.linalg.norm(v) for k, v in tracks.items()}
            level = 0.95 / max(np.abs(v).max() for v in norm.values())
            for k, v in norm.items():
                sf.write(dest / f"{k}.wav", v * level, sr, subtype="PCM_16")
            files = [
                "original.wav",
                "residual_heatmap.png",
                "anomaly_timeline.png",
                *[f"{k}.wav" for k in tracks],
            ]
            if ev:
                for k in ("matched_original", "enhanced_anomaly"):
                    key = (
                        "anomaly_segment.wav" if k == "matched_original" else "enhanced_segment.wav"
                    )
                    e = ev[0]
                    clip = segment(norm[k] * level, e["start_seconds"], e["end_seconds"], 0.25, sr)
                    sf.write(dest / key, clip, sr, subtype="PCM_16")
                    files.append(key)
            meta = dict(
                machine=machine,
                category=category,
                model=name,
                source=p,
                source_label=source[p]["label"],
                source_sha256=checksum(ROOT / p),
                checkpoint=str(runs[name] / "best.pt"),
                checkpoint_sha256=checksum(runs[name] / "best.pt"),
                audit_sha256=checksum(AUDIT),
                truth=truth,
                recording_score=score,
                recording_threshold=cutoffs[name],
                alert=score > cutoffs[name],
                event_threshold=d.threshold,
                events=ev,
                segment_context_s=0.25,
                artifacts={f: checksum(dest / f) for f in files},
            )
            path = dest / "event_metadata.json"
            path.write_text(json.dumps(meta, indent=2, allow_nan=False))
            print(machine, category, name, round(score, 5), meta["alert"], len(ev), flush=True)
            yield path


def verify(index):
    if len(index) != 28:
        raise ValueError("Missing example")
    for key, expected in index.items():
        path = BASE / key
        if checksum(path) != expected:
            raise ValueError("Metadata changed")
        data = json.loads(path.read_text())
        if (
            checksum(ROOT / data["source"]) != data["source_sha256"]
            or checksum(Path(data["checkpoint"])) != data["checkpoint_sha256"]
            or checksum(AUDIT) != data["audit_sha256"]
        ):
            raise ValueError("Changed provenance")
        for file, sha in data["artifacts"].items():
            target = path.parent / file
            if checksum(target) != sha:
                raise ValueError("Artifact changed")
            if target.suffix == ".wav":
                audio, rate = sf.read(target)
                if rate != 16000 or not len(audio) or not np.isfinite(audio).all():
                    raise ValueError("Invalid clip")
            else:
                imread(target)
        if data["model"] == "V2":
            # FLOAT WAV PEAK chunks may differ in write time. Compare all samples.
            np.testing.assert_array_equal(
                sf.read(path.parent / "original.wav")[0],
                sf.read(path.parent.parent / "V3.1" / "original.wav")[0],
            )
    (BASE / "index.json").write_text(json.dumps(index, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    verify({p.relative_to(BASE).as_posix(): checksum(p) for m in ("fan", "pump") for p in build(m)})
