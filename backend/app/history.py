"""Descriptive, fixed-reference monitoring. Scores have no probability meaning."""

from statistics import median
from typing import Any


def trend(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare scans from one position, setting and baseline version in scan order."""
    if not rows:
        return {"state": "insufficient history"}
    y = [float(r["original_score"]) for r in rows]
    rolling = [median(y[max(0, i - 2) : i + 1]) for i in range(len(y))]
    average = y[0]
    for v in y[1:]:
        average = 0.3 * v + 0.7 * average
    recent = y[-12:]
    slope = median(
        [(v - u) / (i - j) for i, v in enumerate(recent) for j, u in enumerate(recent[:i])] or [0.0]
    )
    previous = rows[-4:-1]
    current = rows[-1]["events"]
    repeated = any(
        max(e["low_hz"], p["low_hz"]) < min(e["high_hz"], p["high_hz"])
        for e in current
        for r in previous
        for p in r["events"]
    )
    state = "new" if current else "no flagged event"
    if not current and previous and previous[-1]["events"]:
        state = "resolved in this scan"
    if repeated:
        state = "recurring"
        if len(y) >= 4:
            limit = max(0.01, 0.05 * abs(median(recent)))
            state = "increasing" if slope > limit else "decreasing" if slope < -limit else "stable"
    # Exploratory one-sided cumulative change relative to first five scans.
    change = None
    if len(y) > 5:
        center = median(y[:5])
        scale = max(0.01, median(abs(a - center) for a in y[:5]) * 1.4826)
        total = 0.0
        for i, a in enumerate(y[5:], 6):
            total = max(0.0, total + (a - center) / scale - 0.5)
            if total > 5:
                change = i
                break
    return dict(
        state=state,
        recurring=repeated,
        rolling_median=rolling,
        ewma=average,
        slope_per_scan=slope,
        possible_change_scan=change,
    )
