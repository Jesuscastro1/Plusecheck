"""Synthetic time/band localization and frozen-mask listening controls."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
from pulsecheck_dsp.config import DEFAULT_FEATURES as CFG
from pulsecheck_dsp.enhancement import enhance
from pulsecheck_dsp.personal import analyze, enroll, listen

SR = 16000
KINDS = ["tone", "sweep", "clicks", "impact", "noise", "modulation"]
OUT = Path(".cache/v4-synthetic")


def inject(kind, rng, start):
    duration = {"impact": 0.025, "clicks": 0.02}.get(kind, 0.8)
    t = np.arange(int(SR * duration)) / SR
    lo, hi = 0, 8000
    if kind == "tone":
        lo, hi = 4750, 5250
        x = np.sin(2 * np.pi * 5000 * t)
    elif kind == "sweep":
        lo, hi = 1200, 4800
        x = np.sin(2 * np.pi * (lo * t + (hi - lo) * t * t / (2 * duration)))
    elif kind == "modulation":
        lo, hi = 1800, 2200
        x = np.sin(2 * np.pi * 2000 * t) * (1 + 0.9 * np.cos(2 * np.pi * 10 * t))
    else:
        x = rng.normal(size=t.size)
        if kind == "impact":
            x *= np.exp(-t / 0.006)
    x *= np.hanning(t.size)
    x /= np.sqrt(np.mean(x * x))
    signal = np.zeros(5 * SR)
    truth = []
    for k in range(4 if kind == "clicks" else 1):
        i = start + k * 4000
        signal[i : i + len(t)] = x
        truth.append((i / SR, (i + len(t)) / SR, lo, hi))
    return signal, truth


def iou(a, b, c, d):
    return max(0, min(b, d) - max(a, c)) / (max(b, d) - min(a, c))


def evaluate(events, truth):
    # One-to-one greedy match. Only temporal overlap decides assignment.
    pairs = []
    for i, (a, b, _lo, _hi) in enumerate(truth):
        for j, e in enumerate(events):
            pairs.append((iou(a, b, e["start_s"], e["end_s"]), i, j))
    used = set()
    matches = {}
    for overlap, i, j in sorted(pairs, reverse=True):
        if overlap < 0.5 or i in matches or j in used:
            continue
        used.add(j)
        a, b, lo, hi = truth[i]
        e = events[j]
        matches[i] = dict(
            time_iou=overlap,
            band_iou=iou(lo, hi, e["low_hz"], e["high_hz"]),
            onset_error_ms=1000 * abs(a - e["start_s"]),
            band_center_error_hz=abs((lo + hi - e["low_hz"] - e["high_hz"]) / 2),
        )
    return list(matches.values())


def db(x):
    return 10 * np.log10(np.mean(x.astype(float) ** 2))


def main():
    start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    def background():
        return rng.normal(0, 0.01, SR * 5).astype(np.float32)

    baseline = enroll({str(i): background() for i in range(5)}, mode="steady")
    results = []
    clean = [background() for _ in range(10)]
    alarms = sum(len(analyze(baseline, x, mode="steady")["events"]) for x in clean)
    for kind in KINDS:
        for level in (0, 10):
            samples = []
            matches = []
            for k, bg in enumerate(clean):
                source, truth = inject(kind, np.random.default_rng(100 + k), 12000 + 4300 * k)
                target = (source * 0.01 * 10 ** (level / 20)).astype(np.float32)
                mixture = bg + target
                t0 = perf_counter()
                result = analyze(baseline, mixture, mode="steady")
                t1 = perf_counter()
                preview = listen(mixture, result)
                t2 = perf_counter()
                mask = np.array(result["maps"]["anomaly"], dtype=np.float32)
                filtered = enhance(target, mask, CFG)
                residual = enhance(bg, mask, CFG)
                error = float(np.max(np.abs(preview - filtered - residual)))
                if error > 1e-5 or np.max(np.abs(mixture)) >= 0.99:
                    raise ValueError("invalid component attribution")
                events = result["events"]
                matches.extend(evaluate(events, truth))
                samples.append(
                    dict(
                        expected=len(truth),
                        predicted=len(events),
                        target_db=db(filtered) - db(target),
                        background_db=db(residual) - db(bg),
                        clipped_pct=100 * np.mean(np.abs(preview) >= 1),
                        component_max_error=error,
                        analysis_ms=1000 * (t1 - t0),
                        preview_ms=1000 * (t2 - t1),
                    )
                )
                if k == 0 and level == 10:
                    for tag, clip in [
                        ("original", mixture),
                        ("processed", preview),
                        ("target", target),
                    ]:
                        sf.write(OUT / f"{kind}-{tag}.wav", clip, SR, subtype="FLOAT")
            predicted = sum(s["predicted"] for s in samples)
            expected = sum(s["expected"] for s in samples)
            m = len(matches)
            means = {
                key: float(np.mean([s[key] for s in samples]))
                for key in samples[0]
                if key not in ("predicted", "expected", "component_max_error")
            }
            means["snr_delta_db"] = means["target_db"] - means["background_db"]
            results.append(
                dict(
                    kind=kind,
                    level_db=level,
                    expected=expected,
                    predicted=predicted,
                    matched=m,
                    precision=m / predicted if predicted else None,
                    recall=m / expected,
                    false_events_per_clip=(predicted - m) / len(samples),
                    matched_means={
                        key: float(np.mean([s[key] for s in matches])) for key in matches[0]
                    }
                    if m
                    else None,
                    max_error=max(s["component_max_error"] for s in samples),
                    **means,
                )
            )
    report = dict(
        experiment_id="v4-synthetic",
        agent="2/3",
        hypothesis="Time overlap and soft mask separation depend on signal duration and bandwidth",
        git_commit="b7236529186af4969694fa58a2d613bc6977c717",
        dataset="synthetic-v1",
        split="5 reference plus 10 independent backgrounds reused by condition",
        seed=42,
        training=None,
        enrollment="5 x 5 s",
        architecture="mel-db-1 + soft mask",
        preprocessing="16kHz mono; 64 log-Mel, FFT 1024 hop 512",
        runtime_s=perf_counter() - start,
        memory_bytes=None,
        metrics="greedy tIoU >= .5, component attenuation and SNR",
        clean_events=alarms,
        clean_seconds=50,
        results=results,
        limitations="Synthetic white noise only. No machine or listening claims.",
        recommendation="Use controlled clips for debugging only.",
        reproduce="python tools/research/v4_events.py",
    )
    Path("experiments/v4/events.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(alarms, report["runtime_s"])
    for r in results:
        print(
            r["kind"],
            r["level_db"],
            r["matched"],
            r["predicted"],
            r["expected"],
            round(r["target_db"], 2),
            round(r["snr_delta_db"], 2),
        )


if __name__ == "__main__":
    main()
