"""Synthetic development only. Reuse V4 mixtures with fixed experimental settings."""

import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from pulsecheck_dsp.config import DEFAULT_FEATURES as CFG
from pulsecheck_dsp.enhancement import enhance
from pulsecheck_dsp.melspec import log_mel
from pulsecheck_dsp.normalize import normalize
from pulsecheck_dsp.playback import healthy_power, subtraction
from scipy.ndimage import binary_closing, uniform_filter1d
from scipy.signal import hilbert, stft

from tools.research.v4_events import KINDS, SR, db, inject, iou


def spectra(x, n):
    f, t, z = stft(x, SR, nperseg=n, noverlap=3 * n // 4, boundary=None, padded=False)
    return f, t, np.abs(z) ** 2


def intervals(active, step, pad):
    changes = np.diff(np.r_[0, active, 0])
    return [
        (max(0, i * step - pad), min(5, j * step + pad))
        for i, j in zip(np.where(changes == 1)[0], np.where(changes == -1)[0], strict=True)
    ]


def detect(x, reference_power, haar=False):
    # 4 ms energy with a 1 ms stride. Reference is the healthy average square.
    values = x.astype(float)
    if haar:
        values = (values[::2] - values[1::2]) / np.sqrt(2)
    stride = 8 if haar else 16
    power = uniform_filter1d(values**2, 4 * stride)[::stride]
    active = binary_closing(power > 2.5 * reference_power, structure=np.ones(4))
    return intervals(active, 0.001, 0.006)


def fuse(energy, spectral):
    """Use long coherent spectral runs in preference to fragmented short events."""
    regions = []
    for a, b, *_ in spectral:
        if regions and a - regions[-1][1] <= 0.08:
            regions[-1] = (regions[-1][0], b)
        else:
            regions.append((a, b))
    sustained = [(a, b) for a, b in regions if b - a >= 0.12]
    brief = [
        (a, b)
        for a, b, *_ in energy
        if b - a < 0.12
        and not any(right >= a - 0.05 and left <= b + 0.05 for left, right in sustained)
    ]
    return sorted(sustained + brief)


def locate(x, times):
    out = []
    for a, b in times:
        segment = x[round(a * SR) : round(b * SR)]
        n = min(1024, len(segment))
        f, t, p = spectra(segment, n)
        dominant = np.mean(p, axis=1)
        peak = float(f[np.argmax(dominant)])
        selected = f[dominant >= dominant.max() * 0.05]
        out.append(
            (
                a,
                b,
                max(0, float(selected.min()) - SR / (2 * n)),
                min(SR / 2, float(selected.max()) + SR / (2 * n)),
                peak,
            )
        )
    return out


def score(predicted, truth):
    used = set()
    matched = set()
    errors = []
    pairs = [
        (iou(*p[:2], *g[:2]), i, j) for i, p in enumerate(predicted) for j, g in enumerate(truth)
    ]
    for v, i, j in sorted(pairs, reverse=True):
        if v < 0.5 or i in used or j in matched:
            continue
        used.add(i)
        matched.add(j)
        a, b, low, h, peak = predicted[i]
        c, d, lo, hi = truth[j]
        errors.append(
            [
                v,
                iou(low, h, lo, hi),
                1000 * abs(a - c),
                1000 * abs(b - d),
                abs(peak - (lo + hi) / 2) if hi - lo <= 500 else np.nan,
            ]
        )
    return errors


def describe(x):
    f, t, p = spectra(x, 256)
    sk = (p**2).mean(axis=1) / np.maximum(p.mean(axis=1) ** 2, 1e-25) - 2
    center = int(np.argmax(sk[1:-1])) + 1
    fft = np.fft.rfft(x)
    bins = np.fft.rfftfreq(len(x), 1 / SR)
    narrow = np.fft.irfft(fft * (np.abs(bins - f[center]) <= 250))

    def modulation(y):
        env = np.abs(hilbert(y))
        power = np.abs(np.fft.rfft(env - env.mean()))
        return float(bins[1 + np.argmax(power[1:501])])

    cep = np.fft.irfft(np.log(np.maximum(np.abs(fft), 1e-10)))
    fundamental = int(np.argmax(np.abs(fft[1 : len(fft) // 3]))) + 1
    ratios = sum(abs(fft[k * fundamental]) ** 2 for k in range(1, 4)) / sum_power(fft)
    return dict(
        sk_max=float(sk[center]),
        selected_hz=float(f[center]),
        envelope_peak_hz=modulation(x),
        guided_peak_hz=modulation(narrow),
        cepstral_peak_ms=float((16 + np.argmax(np.abs(cep[16:320]))) * 1000 / SR),
        harmonic_fraction=float(ratios),
    )


def sum_power(x):
    return float(np.sum(np.abs(x) ** 2)) + 1e-20


def aggregate(trials):
    tp = sum(len(t[2]) for t in trials)
    actual = sum(t[0] for t in trials)
    detected = sum(t[1] for t in trials)
    errors = [e for t in trials for e in t[2]]
    names = ["time_iou", "band_iou", "onset_ms", "offset_ms", "peak_hz_error"]
    out = dict(
        clips=len(trials),
        truth=actual,
        predicted=detected,
        matched=tp,
        recall=tp / actual,
        precision=tp / detected if detected else None,
        f1=2 * tp / (detected + actual),
    )
    for i, name in enumerate(names):
        values = [r[i] for r in errors if np.isfinite(r[i])]
        out[name] = float(np.mean(values)) if values else None
    return out


def main():
    start = perf_counter()
    rng = np.random.default_rng(42)
    clips = [rng.normal(0, 0.01, SR * 5).astype(np.float32) for _ in range(15)]
    refs = clips[:5]
    clean = clips[5:]
    ref = float(np.mean(np.square(refs)))
    healthy = healthy_power(refs, CFG)
    trials = defaultdict(list)
    costs = defaultdict(list)
    enhancements = defaultdict(list)
    diagnostics = {}

    def run(x):
        result = {}
        for haar in (False, True):
            now = perf_counter()
            key = "haar" if haar else "energy"
            result[key] = locate(x, detect(x, ref, haar))
            costs[key].append((perf_counter() - now) * 1000)
        for n in (256, 512, 1024, 2048, 4096, 8192):
            now = perf_counter()
            f, t, p = spectra(x, n)
            # Exclude DC and Nyquist. For white noise E[bin power]=1.5*variance/n.
            power = p[1:-1] * n / (1.5 * ref)
            hits = (power.max(axis=0) > 25) | (power.mean(axis=0) > 2.5)
            step = n / (4 * SR)
            spans = intervals(hits, step, 0)
            result[str(n)] = locate(x, [(a + 2 * step, min(5, b + 2 * step)) for a, b in spans])
            costs[str(n)].append((perf_counter() - now) * 1000)
        now = perf_counter()
        result["fusion"] = locate(x, fuse(result["energy"], result["1024"]))
        costs["fusion"].append(
            costs["energy"][-1] + costs["1024"][-1] + (perf_counter() - now) * 1000
        )
        return result

    false = defaultdict(int)
    for bg in clean:
        for key, hits in run(bg).items():
            false[key] += len(hits)
    for kind in KINDS:
        for level in (0, 10):
            for k, bg in enumerate(clean):
                event, truth = inject(kind, np.random.default_rng(100 + k), 12000 + 4300 * k)
                target = (event * 0.01 * 10 ** (level / 20)).astype(np.float32)
                x = target + bg
                for key, hits in run(x).items():
                    trials[key, kind, level].append((len(truth), len(hits), score(hits, truth)))
                if k == 0 and level == 10:
                    diagnostics[kind] = describe(x)
                for name in ("subtraction", "wiener"):
                    now = perf_counter()
                    if name == "subtraction":
                        mask = subtraction(x, healthy, CFG)
                    else:
                        power = np.exp(log_mel(normalize(x), CFG))
                        mask = power / (power + healthy)
                    preview = enhance(x, mask, CFG)
                    costs[name].append((perf_counter() - now) * 1000)
                    signal = enhance(target, mask, CFG)
                    noise = enhance(bg, mask, CFG)
                    if np.max(np.abs(signal + noise - preview)) > 1e-5:
                        raise ValueError("Invalid linear attribution")
                    keep = db(signal) - db(target)
                    gain = keep - db(noise) + db(bg)
                    enhancements[name, kind].append([keep, gain, np.max(np.abs(preview))])
    results = {}
    for key in false:
        figures = {
            f"{kind}_{level}": aggregate(trials[key, kind, level])
            for kind in KINDS
            for level in (0, 10)
        }
        figures["all"] = aggregate(
            [trial for (method, _, _), items in trials.items() if method == key for trial in items]
        )
        figures["false_events_per_clean_clip"] = false[key] / len(clean)
        results[key] = figures
        print(key, figures["all"], false[key])
    playback = {
        f"{name}_{kind}": dict(
            target_db=float(np.mean(data, axis=0)[0]),
            snr_change_db=float(np.mean(data, axis=0)[1]),
            max_peak=float(np.max(data, axis=0)[2]),
        )
        for (name, kind), data in enhancements.items()
    }
    report = dict(
        experiment_id="V41-E018-E028",
        agent=7,
        git_commit="12878d1",
        hypothesis="Short energy windows improve time matching on short injected events",
        dataset="v4 synthetic white noise",
        split="development controls",
        training=None,
        enrollment="5 healthy 5 s clips",
        seed=42,
        preprocessing="16 kHz mono",
        architecture="linear STFT; Haar detail; energy; independent masks",
        metrics="event metrics, component SNR, elapsed ms",
        runtime_s=perf_counter() - start,
        memory_bytes=None,
        results=results,
        examples=diagnostics,
        enhancement=playback,
        latency_median_ms={k: float(np.median(v)) for k, v in costs.items()},
        limitations="No reliable RPM for E025. Synthetic only.",
        recommendation="Validate on independent real backgrounds before use.",
        reproduce="python -m tools.research.v41_events",
    )
    Path("experiments/v41/events.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
