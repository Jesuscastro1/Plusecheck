"""Personalized, unsynchronized healthy references. No trained model required."""

from hashlib import sha256
from typing import Any

import numpy as np

from pulsecheck_dsp.config import DEFAULT_FEATURES as CFG
from pulsecheck_dsp.enhancement import enhance, segment
from pulsecheck_dsp.localization import events
from pulsecheck_dsp.melspec import log_mel, mel_centers
from pulsecheck_dsp.normalize import Audio
from pulsecheck_dsp.quality import QualityConfig, check_quality

QUALITY = QualityConfig(max_seconds=30)
VERSION = "mel-db-1"
FLOOR_DB = 2.0
Record = dict[str, Any]


def _db(audio: Audio) -> Audio:
    return np.asarray(log_mel(audio, CFG) * (10 / np.log(10)), dtype=np.float32)


def _hash(audio: Audio) -> str:
    return sha256(audio.astype("<f4", copy=False).tobytes()).hexdigest()


def enroll(recordings: dict[str, Audio], *, mode: str, verified: bool = False) -> Record:
    """Callers supply one machine and mode only. Verification is an explicit attestation."""
    if not mode.strip() or not 1 <= len(recordings) <= 15:
        raise ValueError("Require operating mode and 1 to 15 references")
    reviews: dict[str, Record] = {}
    result: Record = dict(
        version=VERSION,
        mode=mode,
        reference_ids=list(recordings),
        reviews=reviews,
        state="insufficient_recording_quality",
    )
    hashes: set[str] = set()
    for key, clip in recordings.items():
        quality = check_quality(clip, CFG.sr, QUALITY)
        reviews[key] = quality.to_dict()
        digest = _hash(clip)
        reviews[key]["sha256"] = digest
        if digest in hashes:
            reviews[key].update(passed=False, reasons=[*quality.reasons, "Duplicate reference"])
        hashes.add(digest)
    if any(not r["passed"] for r in reviews.values()):
        return result

    clips = [_db(x) for x in recordings.values()]
    # Stratify in time so a long recording has no more votes than a short one.
    count = min(x.shape[1] for x in clips)
    frames = np.concatenate(
        [x[:, np.linspace(0, x.shape[1] - 1, count, dtype=int)] for x in clips], axis=1
    )
    center = np.median(frames, axis=1)
    mad = np.median(np.abs(frames - center[:, None]), axis=1)
    profiles = np.stack([np.median(x, axis=1) for x in clips])
    distances = np.mean(np.abs(profiles - np.median(profiles, axis=0)), axis=1)
    median = float(np.median(distances))
    limit = median + max(3.0, 4.0 * float(np.median(np.abs(distances - median))))
    for key, distance in zip(recordings, distances, strict=True):
        reviews[key]["profile_distance_db"] = float(distance)
        if distance > limit:
            reviews[key]["reasons"] = ["Unusual spectrum. Review and re-record baseline."]
            reviews[key]["passed"] = False
    if np.any(distances > limit):
        result["state"] = "re_enrollment_recommended"
        return result
    if median > 6.0:
        result["state"] = "inconsistent_operating_conditions"
        return result

    state = "unverified" if len(clips) < 5 else ("verified" if verified else "provisional")
    result.update(
        state=state,
        center_db=center.tolist(),
        mad_db=mad.tolist(),
        floor_db=FLOOR_DB,
        sr=CFG.sr,
        fft=CFG.n_fft,
        hop=CFG.hop,
    )
    return result


def _events(z: Audio, delta: Audio) -> list[Record]:
    """Group adjacent high-evidence frames. Report the dominant band per interval."""
    active = np.flatnonzero(z.max(axis=0) >= 6)
    if not active.size:
        return []
    hz = mel_centers(CFG)[1:-1]
    output: list[Record] = []
    for run in np.split(active, np.flatnonzero(np.diff(active) > 2) + 1):
        first, last = int(run[0]), int(run[-1])
        block = z[:, first : last + 1]
        band, t = np.unravel_index(block.argmax(), block.shape)
        peak = float(block[band, t])
        change = float(delta[band, first + t])
        lo = hi = int(band)
        while lo and block[lo - 1, t] >= 6:
            lo -= 1
        while hi + 1 < len(hz) and block[hi + 1, t] >= 6:
            hi += 1
        output.append(
            dict(
                id=f"event-{first}",
                start_s=first * CFG.hop / CFG.sr,
                end_s=(last * CFG.hop + CFG.n_fft) / CFG.sr,
                low_hz=float((hz[lo] + hz[lo - 1]) / 2) if lo else CFG.fmin,
                high_hz=float((hz[hi] + hz[hi + 1]) / 2) if hi + 1 < len(hz) else CFG.fmax,
                peak_hz=float(hz[band]),
                change_db=change,
                score=peak,
                persistence=len(run) / block.shape[1],
                repetition_s=None,
                evidence="increased band power" if change > 0 else "reduced band power",
            )
        )
    # Require four separate onsets in one band, with the same direction.
    groups: dict[tuple[float, bool], list[Record]] = {}
    for event in output:
        groups.setdefault((event["peak_hz"], event["change_db"] > 0), []).append(event)
    for group in groups.values():
        if len(group) < 4:
            continue
        gaps = np.diff([event["start_s"] for event in group])
        period = float(np.median(gaps))
        if np.max(abs(gaps - period)) <= max(CFG.hop / CFG.sr, period * 0.1):
            for event in group:
                event["repetition_s"] = period
    return output


def _deviation(baseline: Record, db: Audio) -> tuple[Audio, Audio, Audio]:
    center = np.asarray(baseline["center_db"], dtype=np.float32)[:, None]
    mad = np.asarray(baseline["mad_db"], dtype=np.float32)[:, None]
    delta = db - center
    return center, delta, np.abs(delta) / np.maximum(1.4826 * mad, FLOOR_DB)


def deviation_maps(baseline: Record, db: Audio) -> Record:
    """Every display map follows from the current dB map and its stored baseline."""
    center, delta, z = _deviation(baseline, db)
    times = (np.arange(db.shape[1]) * CFG.hop + CFG.n_fft / 2) / CFG.sr
    return dict(
        time_s=times.tolist(),
        frequency_hz=mel_centers(CFG)[1:-1].tolist(),
        reference_db=np.broadcast_to(center, db.shape).tolist(),
        current_db=db.tolist(),
        difference_db=delta.tolist(),
        anomaly=z.tolist(),
    )


def analyze(baseline: Record, audio: Audio, *, mode: str) -> Record:
    """Return raw-amplitude log-Mel deviations, no fault probability."""
    if (
        baseline.get("version") != VERSION
        or baseline.get("mode") != mode
        or baseline.get("state") not in ("unverified", "provisional", "verified")
    ):
        raise ValueError("Incompatible baseline or operating mode")
    qc = check_quality(audio, CFG.sr, QUALITY)
    if not qc.passed:
        raise ValueError(", ".join(qc.reasons))
    digest = _hash(audio)
    if any(r["sha256"] == digest for r in baseline["reviews"].values()):
        raise ValueError("Current recording duplicates a reference")
    db = _db(audio)
    _, delta, z = _deviation(baseline, db)
    n = max(1, int(np.ceil(z.size * 0.05)))
    score = float(np.partition(z.ravel(), -n)[-n:].mean())
    return dict(
        score=score,
        events=events(z, delta),
        detector="tf-43",
        sha256=digest,
        quality=qc.to_dict(),
        maps=deviation_maps(baseline, db),
    )


def listen(audio: Audio, result: Record, *, event_id: str | None = None) -> Audio:
    """Processed preview only. Attenuate background or excerpt original with context."""
    if _hash(audio) != result["sha256"]:
        raise ValueError("Analysis does not match recording")
    if event_id is not None:
        for event in result["events"]:
            if event["id"] == event_id:
                return segment(audio, event["start_s"], event["end_s"], sr=CFG.sr)
        raise ValueError("Unknown event")
    mask = np.asarray(result["maps"]["anomaly"], dtype=np.float32)
    return enhance(audio, mask, CFG)
