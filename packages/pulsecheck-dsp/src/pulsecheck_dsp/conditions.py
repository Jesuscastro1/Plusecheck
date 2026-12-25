"""Advisory recording comparisons. Never infer a mechanical state or reject gain alone."""

from hashlib import sha256
from typing import Any

import numpy as np

from .normalize import Audio, validate_audio

SR = 16000
Record = dict[str, Any]


def describe(audio: Audio) -> Record:
    validate_audio(audio)
    if not SR * 2.5 <= audio.size <= SR * 30:
        raise ValueError("Expected 2.5–30 seconds at 16 kHz")
    block = SR // 4
    x = audio[: len(audio) // block * block].astype(float).reshape(-1, block)
    rms = np.sqrt(np.mean(x * x, axis=1))
    db = 20 * np.log10(np.maximum(1e-9, rms))
    power = abs(np.fft.rfft(x * np.hanning(block)))[:, 1:] ** 2
    bands = power.reshape(len(x), 40, 50).sum(axis=-1)
    levels = 10 * np.log10(np.maximum(1e-12, bands))
    profile = np.median(levels, axis=0)
    flux = np.mean(abs(np.diff(levels - db[:, None], axis=0)), axis=1)
    timeline: list[Record] = []
    for i, v in enumerate(db):
        phase = "steady candidate"
        if v < -60:
            phase = "quiet or dropout"
        elif i and abs(v - db[i - 1]) > 6:
            phase = "level rise" if v > db[i - 1] else "level drop"
        elif i and flux[i - 1] > 6:
            phase = "spectrum transition"
        if not timeline or timeline[-1]["state"] != phase:
            timeline.append(dict(state=phase, start_s=i / 4, end_s=(i + 1) / 4))
        else:
            timeline[-1]["end_s"] = (i + 1) / 4
    return dict(
        version="conditions-1",
        duration_s=len(audio) / SR,
        sample_rate=SR,
        level_dbfs=float(np.median(db)),
        quiet_frame_dbfs=float(np.percentile(db, 10)),
        snr_db=None,
        clipping=float(np.mean(abs(audio) >= 0.999)),
        dropout_fraction=float(np.mean(db < -60)),
        spread_db=float(np.ptp(np.percentile(db, [10, 90]))),
        bands_db=profile.tolist(),
        timeline=timeline,
    )


def compare(reference: Record, current: Record) -> Record:
    a = np.asarray(reference["bands_db"])
    b = np.asarray(current["bands_db"])
    delta = b - a
    valid = a > np.max(a) - 50
    gain = float(np.median(delta[valid]))
    residual = delta - gain
    shape = float(np.median(abs(residual[valid])))
    issues = []
    if abs(gain) > 6:
        issues.append("Check microphone distance and volume. The machine may also have changed.")
    elif abs(gain) > 3:
        issues.append("Confirm the same microphone position and gain.")
    if shape > 3:
        issues.append("Frequency balance changed. Check orientation and operating mode.")
    if current["spread_db"] > max(6.0, reference["spread_db"] + 3):
        issues.append("Level changed during the recording. Check movement and load.")
    if current["dropout_fraction"] > 0.05:
        issues.append("Quiet gaps detected.")
    if current["clipping"] > 0.001:
        issues.append("Possible clipping. Repeat at a safer input level.")
    return dict(
        gain_db=gain,
        shape_db=shape,
        raw_band_change_db=delta.tolist(),
        compensated_db=residual.tolist(),
        guidance=issues,
        status="check conditions" if issues else "no mismatch detected",
        timeline=current["timeline"],
        snr_db=None,
    )


def review(clips: dict[str, Audio]) -> Record:
    """Advisory only. The five-clip minimum is unchanged for stored monitoring."""
    if not 1 <= len(clips) <= 15:
        raise ValueError("Use one to fifteen clips")
    keys = sorted(clips, key=lambda k: sha256(clips[k].tobytes()).digest())
    conditions = [describe(clips[k]) for k in keys]
    bands = np.array([c["bands_db"] for c in conditions])
    distances = np.abs(bands[:, None] - bands[None, :]).mean(axis=2)
    index = int(distances.sum(axis=1).argmin())
    reference = dict(conditions[index])
    for key in (
        "level_dbfs",
        "quiet_frame_dbfs",
        "spread_db",
        "dropout_fraction",
        "clipping",
        "duration_s",
    ):
        reference[key] = float(np.median([c[key] for c in conditions]))
    reference.update(
        bands_db=np.median(bands, axis=0).tolist(), version="conditions-2", timeline=[]
    )
    changes = [compare(reference, c) for c in conditions]
    n = len(clips)
    state = "additional recording requested" if n < 5 else "sufficiently consistent"
    if n == 1:
        state = "unverified"
    elif n == 2:
        state = "provisional"
    if any(c["shape_db"] > 3 for c in changes):
        state = "inconsistent operating state or recording position"
    elif any(c["guidance"] for c in changes):
        state = "confirm recording position"
    if any(c["level_dbfs"] < -55 or c["clipping"] > 0.001 for c in conditions):
        state = "poor recording quality"
    return dict(
        state=state,
        remaining=max(0, 5 - n),
        reference=reference,
        medoid=keys[index],
        changes=changes,
        spread_db=float(np.ptp([c["level_dbfs"] for c in conditions])),
    )
