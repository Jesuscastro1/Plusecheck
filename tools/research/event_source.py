"""Source-only localization floor on matched development recordings."""

import numpy as np
from data21 import split
from event_audit import CFG, Q, evaluate_model, save
from full_source import fold
from matrix import cached


def evaluate(machine, unit):
    train, val, _ = fold(machine, unit)
    x = np.stack([cached(p, CFG) for p in train])
    median = np.median(x, axis=(0, 2))[:, None]
    mad = np.maximum(np.median(abs(x - median), axis=(0, 2))[:, None], 1e-6)

    def heat(mel):
        return abs(mel - median) / mad

    peaks = [heat(cached(p, CFG)).max() for p in val]
    levels = {key: float(np.quantile(peaks, q)) for key, q in Q.items()}
    eligible = set(split(machine, unit)[2])
    assert len(eligible) == 192
    levels["matched"] = float(
        np.quantile([v for p, v in zip(val, peaks, strict=True) if p in eligible], 0.99)
    )
    print(machine, unit, levels, flush=True)
    return list(evaluate_model(machine, unit, CFG, heat, levels)), [
        dict(machine=machine, unit=unit, index=i, peak=p, matched=int(val[i] in eligible))
        for i, p in enumerate(peaks)
    ]


if __name__ == "__main__":
    rows = []
    peaks = []
    for m in ("fan", "pump"):
        for unit in ("id_00", "id_02", "id_04"):
            scores, values = evaluate(m, unit)
            rows.extend(scores)
            peaks.extend(values)
    save("event-source", [r for r in rows if r["quantile"] != "matched"])
    save("event-source192", [dict(r, quantile="99") for r in rows if r["quantile"] == "matched"])
    save("event-source-peaks", peaks)
