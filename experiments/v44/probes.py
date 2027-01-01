"""Timing and injection probes on a fixed normal query per development unit."""

import io
import json
import time

import numpy as np
import torch
from pulsecheck_dsp import personal
from pulsecheck_dsp.enhancement import enhance
from threadpoolctl import threadpool_limits

from experiments.v41.cache import UNITS, load
from experiments.v42.common import banks, dataset

from .events import bursts, channels
from .mil import Bag, windows
from .study import OUT, ROOT, fit


def timed(fn):
    durations = []
    for _ in range(3):
        start = time.perf_counter()
        result = fn()
        durations.append(1000 * (time.perf_counter() - start))
    return result, float(np.median(durations))


def frames(x):
    spectrum = np.fft.rfft(x.reshape(-1, 400) * np.hanning(400))[:, 1:]
    return torch.tensor(
        np.log(np.maximum((abs(spectrum) ** 2).reshape(-1, 20, 10).sum(-1), 1e-12)),
        dtype=torch.float,
    )


def challenge(x, net, mu, sd):
    samples = [x]
    rng = np.random.default_rng(4409)
    for start in [1.1, 4.6, 8.1]:
        for length in [80, 1600]:
            a = round(start * 16000)
            clip = x.copy()
            clip[a : a + length] += x.std() * 4 * rng.normal(size=length)
            samples.append(clip)
    bag, times = windows(torch.stack([frames(c) for c in samples]), 20)
    output = net((bag - mu) / sd)
    result = []
    for j, clip in enumerate(samples[1:]):
        start = [1.1, 4.6, 8.1][j // 2]
        end = start + [0.005, 0.1][j % 2]
        mask = torch.tensor([a < end and b > start for a, b in times])
        weights = output["weights"]
        drift = weights[j + 1] - weights[0]
        delta = output["logit"][j + 1] - output["logit"][0]
        result.append(
            dict(
                start=start,
                end=end,
                peak_hit=bool(mask[weights[j + 1].argmax()]),
                mass_change=float(drift[mask].sum()),
                logit_change=float(delta),
                clipped=bool(max(abs(clip)) > 1),
            )
        )
    return result


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data, y = dataset()
    cache = np.load(ROOT / "verified.npz")
    np.testing.assert_array_equal(y, cache["y"])
    X, _ = windows(torch.from_numpy(cache["x"]), 20)
    output = {}
    for i, (u, b) in enumerate(zip(UNITS, data, strict=True)):
        ref = personal.enroll(
            {str(j): load(b["paths"][j]) for j in banks(b)[0]}, mode="development"
        )
        idx = np.flatnonzero(y[i] == 0)[0]
        x = load(b["paths"][idx])
        torch.testing.assert_close(frames(x), torch.from_numpy(cache["x"][i, idx]))
        unit = {}
        for length, clip in [(10, x), (15, np.r_[x, x[:80000]])]:
            analysis, ms = timed(
                lambda ref=ref, clip=clip: personal.analyze(ref, clip, mode="development")
            )
            maps = analysis["maps"]
            z, d = [np.asarray(maps[k], dtype="f") for k in ("anomaly", "difference_db")]
            _, events = timed(lambda z=z, d=d: personal.events(z, d))
            _, listen = timed(lambda clip=clip, analysis=analysis: personal.listen(clip, analysis))
            _, burst = timed(
                lambda clip=clip, length=length: bursts(channels(clip, 128)["high"], length)
            )
            _, features = timed(lambda clip=clip: windows(frames(clip), 20))
            error = abs(enhance(clip, np.zeros_like(z), personal.CFG) - clip)
            unit[length] = dict(
                analysis_ms=ms,
                event_ms=events,
                enhancement_ms=listen,
                transient_ms=burst,
                feature_ms=features,
                max_error=float(error.max()),
            )

        def inspect(net, mu, sd, unit=unit, x=x):
            unit["injection"] = challenge(x, net, mu, sd)

        _, scores, _ = fit(X, torch.tensor(y, dtype=torch.float), i, "attention", 44, probe=inspect)
        np.testing.assert_allclose(
            scores[0], np.load(ROOT / "attention-20-44.npz")["scores"][i, 0], atol=1e-5
        )
        output[u] = unit
    sizes = {}
    for name, model in {
        "mean": Bag("mean"),
        "attention": Bag("attention"),
        "cnn64": Bag("attention", "group"),
        "cnn128": Bag("attention", "group", 128),
    }.items():
        buf = io.BytesIO()
        torch.save(model.state_dict(), buf)
        sizes[name] = buf.tell()
    try:
        import psutil
    except ImportError:
        peak = None
    else:
        peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    (OUT / "probes.json").write_text(
        json.dumps(dict(units=output, bytes=sizes, peak_process_bytes=peak), indent=2)
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
