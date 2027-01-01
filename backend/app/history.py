"""Descriptive, fixed-reference monitoring. Scores have no probability meaning."""

from statistics import median
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]

Event = dict[str, Any]


def distance(a: Event, b: Event) -> float:
    if a.get("change_db", 0) * b.get("change_db", 0) < 0:
        return 100.0
    lo = max(a["low_hz"], b["low_hz"])
    hi = min(a["high_hz"], b["high_hz"])
    width = max(a["high_hz"], b["high_hz"]) - min(a["low_hz"], b["low_hz"])

    def peak(e: Event) -> float:
        return float(e.get("peak_hz", (e["low_hz"] + e["high_hz"]) / 2))

    drift = abs(peak(a) - peak(b)) / max(35.0, 0.05 * max(peak(a), peak(b)))
    if width <= 0 or (hi <= lo and drift > 1):
        return 100.0
    cost = 1 - max(0.0, hi - lo) / width + 0.4 * drift
    for key in ("duration_s", "change_db", "repetition_s"):
        x, y = a.get(key), b.get(key)
        if x and y:
            cost += 0.4 * abs(x - y) / max(abs(x), abs(y))
    return float(cost)


def tracks(previous: list[Event], current: list[Event]) -> list[Event]:
    matches: list[list[Event]] = [[] for _ in current]
    if not current:
        return []
    for row in previous:
        old = row["events"]
        if not old or row.get("conditions", {}).get("guidance"):
            continue
        costs = np.array([[distance(e, p) for p in old] for e in current])
        # A private unmatched slot for each current event.
        ixs, jxs = linear_sum_assignment(np.c_[costs, np.full((len(current), len(current)), 1.9)])
        for i, j in zip(ixs, jxs, strict=True):
            if j < len(old) and costs[i, j] < 1.9:
                matches[i].append(old[j])
    out = []
    for e, past in zip(current, matches, strict=True):
        state = "recurring" if past else "new"
        if past and all("change_db" in p for p in [*past, e]):
            before = median(abs(p["change_db"]) for p in past)
            delta = abs(e["change_db"]) - before
            state = (
                "stable"
                if abs(delta) <= max(1, 0.1 * before)
                else ("increasing" if delta > 0 else "decreasing")
            )
        out.append(dict(id=e.get("id"), state=state, matches=len(past)))
    return out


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
    last = rows[-1]
    previous = [
        r
        for r in rows[-4:-1]
        if all(r.get(k) == last.get(k) for k in ("version", "mode", "position", "device"))
    ]
    current = last["events"]
    changes = tracks([] if last.get("conditions", {}).get("guidance") else previous, current)
    repeated = any(c["matches"] for c in changes)
    state = "new" if current else "no flagged event"
    if not current and previous and previous[-1]["events"]:
        state = "resolved in this scan"
    if repeated:
        states = {c["state"] for c in changes if c["matches"]}
        state = states.pop() if len(states) == 1 else "recurring"
        if len(y) >= 4 and len(current) == 1 and "change_db" not in current[0]:
            # Legacy summaries may lack any per-event measurement.
            limit = max(0.01, 0.05 * abs(median(recent)))
            state = "increasing" if slope > limit else "decreasing" if slope < -limit else "stable"
    if last.get("conditions", {}).get("guidance"):
        state = "recording conditions differ"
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
        event_progression=changes,
        rolling_median=rolling,
        ewma=average,
        slope_per_scan=slope,
        possible_change_scan=change,
    )
