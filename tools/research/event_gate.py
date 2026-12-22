"""Compare before/after time gating on the original Phase 2 subtraction stems."""

import json
from pathlib import Path

import numpy as np
from event_audit import CFG, bank, deviation, events, load_wav, log_mel, normalize, save
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.enhancement import enhance, gated_playback
from pulsecheck_dsp.playback import healthy_power, subtraction


def evaluate(machine):
    clips = bank(machine, "id_04")
    heat = deviation(clips)
    threshold = np.quantile([heat(log_mel(normalize(c), CFG)).max() for c in clips[10:]], 0.99)
    for bins in (64, 128):
        cfg = FeatureConfig(n_mels=bins)
        reference = healthy_power(clips[:10], cfg)
        for folder in sorted(Path("ml/artifacts/playback").glob(machine + "-[0-2]-*")):
            info = json.loads((folder / "truth.json").read_text())
            mixed, sr = load_wav(folder / "combined.wav")
            clean = load_wav(folder / "clean.wav")[0]
            target = load_wav(folder / "injection.wav")[0]
            detects = events(heat(log_mel(normalize(mixed), CFG)), CFG, 10, threshold=threshold)
            intervals = [(d["start_seconds"], d["end_seconds"]) for d in detects]
            scale = 0.125 / max(1.0, *(np.abs(a).max() for a in (mixed, clean, target)))
            mask = subtraction(mixed, reference, cfg)
            output = enhance(target * scale, mask, cfg)
            gated = gated_playback(target * scale, output, intervals, enabled=True)
            outside = np.ones(len(target), dtype=bool)
            if not info["negative"]:
                truth = info["truth"]
                outside[round(sr * truth["start_seconds"]) : round(sr * truth["end_seconds"])] = (
                    False
                )
            row = dict(
                bins=bins, name=folder.name, negative=int(info["negative"]), detections=len(detects)
            )
            for key, y in [("before", output), ("after", gated)]:
                row[key] = float(
                    np.sum(y[outside].astype(float) ** 2) / max(1e-20, np.sum(y.astype(float) ** 2))
                )
            bg = enhance(clean * scale, mask, cfg)
            gated_bg = gated_playback(clean * scale, bg, intervals, enabled=True)
            for key, y in [("bg_before", bg), ("bg_after", gated_bg)]:
                row[key] = float(
                    np.linalg.norm((y - clean * scale)[outside])
                    / np.linalg.norm(clean[outside] * scale)
                )
            yield row


if __name__ == "__main__":
    rows = [r for m in ("fan", "pump") for r in evaluate(m)]
    assert len(rows) == 120
    save("event-gate", rows)
    for b in [64, 128]:
        group = [r for r in rows if not r["negative"] and r["bins"] == b]
        print(b, len(group), sum(r["detections"] > 0 for r in group))
        for k in ("before", "after", "bg_before", "bg_after"):
            values = [r[k] for r in group]
            print(k, np.median(values), np.mean(values), max(values))
