"""Loopback research service. One opaque browser capability per local owner."""

import base64
import hashlib
import io
import json
import logging
import os
import re
import sqlite3
import time
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pulsecheck_dsp.conditions as conditions
import pulsecheck_dsp.personal as personal
import soundfile as sf
import soxr
from pulsecheck_dsp.localization import preview
from pulsecheck_dsp.normalize import Audio

from .history import trend
from .manuals import explain, load_catalog
from .retrieval import offline_index

logger = logging.getLogger(__name__)
Record = dict[str, Any]
SCHEMA = """
PRAGMA foreign_keys=ON;
PRAGMA secure_delete=ON;
CREATE TABLE IF NOT EXISTS machines(
 id TEXT PRIMARY KEY, owner TEXT, metadata TEXT, touched REAL);
CREATE TABLE IF NOT EXISTS profiles(
 machine TEXT REFERENCES machines ON DELETE CASCADE, version INTEGER,
 data TEXT, reference BLOB, PRIMARY KEY(machine,version));
CREATE TABLE IF NOT EXISTS scans(
 id TEXT PRIMARY KEY, machine TEXT REFERENCES machines ON DELETE CASCADE,
 summary TEXT, maps TEXT, audio BLOB);
PRAGMA user_version=1;
"""


def decode(value: object) -> Audio:
    if not isinstance(value, str) or len(value) > 8_000_000:
        raise ValueError("Expected a base64 WAV file up to 6 MB")
    try:
        with sf.SoundFile(io.BytesIO(base64.b64decode(value, validate=True))) as f:
            if f.format not in ("WAV", "WAVEX"):
                raise ValueError("Use a WAV file. Other audio formats are not supported.")
            if (
                f.channels not in (1, 2)
                or not 16000 <= f.samplerate <= 96000
                or not 5 * f.samplerate <= f.frames <= 30 * f.samplerate
            ):
                raise ValueError("Use a 5–30 second mono or stereo WAV, 16–96 kHz")
            channels = f.read(dtype="float32", always_2d=True)
            if (
                len(channels) != f.frames
                or not np.isfinite(channels).all()
                or np.max(abs(channels)) > 1
            ):
                raise ValueError("Incomplete or invalid audio")
            # Preserve existing first-channel profiles, including opposite-phase stereo.
            samples = channels[:, 0]
            if f.channels == 2 and not np.any(samples):
                samples = channels[:, 1]
            return np.asarray(soxr.resample(samples, f.samplerate, 16000), dtype=np.float32)
    except (RuntimeError, OverflowError, TypeError) as exc:
        raise ValueError("Invalid WAV file") from exc


def wav(audio: Audio) -> bytes:
    out = io.BytesIO()
    sf.write(out, audio, 16000, format="WAV", subtype="FLOAT")
    return out.getvalue()


def field(body: Record, name: str, optional: bool = False) -> str:
    v = body.get(name, "")
    if not isinstance(v, str) or len(v) > 240 or (not optional and not v.strip()):
        raise ValueError(f"Check the {name} field (up to 240 characters)")
    return v.strip()


def stamp() -> str:
    return datetime.now(UTC).isoformat()


def capture_settings(body: Record, n: int) -> list[Record]:
    settings = body.get("capture_settings", [])
    if not isinstance(settings, list) or len(settings) not in (0, n):
        raise ValueError("Expected one set of microphone settings per clip")
    for row in settings:
        if not isinstance(row, dict):
            raise ValueError("Invalid microphone settings")
        for key, value in row.items():
            if key in ("sampleRate", "channelCount") and type(value) is int and 0 < value <= 384000:
                continue
            if (
                key in ("autoGainControl", "noiseSuppression", "echoCancellation")
                and type(value) is bool
            ):
                continue
            raise ValueError("Unexpected microphone metadata")
    return settings


def valid_token(token: str) -> bool:
    return re.fullmatch("[a-f0-9]{64}", token) is not None


def pack_map(current_db: list[list[float]]) -> bytes:
    return zlib.compress(np.asarray(current_db, dtype="<f4").tobytes())


def unpack_maps(stored: bytes | str, baseline: Record) -> Record:
    """Rebuild display maps. Older scans hold every map as JSON text."""
    if isinstance(stored, str):
        maps: Record = json.loads(stored)
        return maps
    bands = len(baseline["center_db"])
    current = np.frombuffer(zlib.decompress(stored), dtype="<f4").reshape(bands, -1)
    return personal.deviation_maps(baseline, current.astype(np.float32))


def dumps(data: object) -> str:
    return json.dumps(data, allow_nan=False, separators=(",", ":"))


class Monitor:
    def __init__(self, db: sqlite3.Connection, days: int = 30):
        if not 1 <= days <= 3650:
            raise ValueError("Retention requires 1–3650 days")
        self.db = db
        if db.execute("PRAGMA user_version").fetchone()[0] not in (0, 1):
            raise RuntimeError("Unsupported database version")
        db.executescript(SCHEMA)
        self.days = days

    def handle(self, token: str, method: str, path: str, body: Record) -> Any:
        if not valid_token(token):
            raise PermissionError
        owner = hashlib.sha256(token.encode()).hexdigest()
        now = time.time()
        with self.db:
            self.db.execute("DELETE FROM machines WHERE touched<?", (now - self.days * 86400,))
        with self.db:
            return self.route(owner, method, path.strip("/").split("/"), body)

    def route(self, owner: str, method: str, parts: list[str], b: Record) -> Any:
        sql = self.db.execute
        if parts == ["machines"]:
            if method == "GET":
                return [
                    json.loads(r[0])
                    for r in sql(
                        "SELECT metadata FROM machines WHERE owner=? ORDER BY touched DESC",
                        (owner,),
                    )
                ]
            if method != "POST":
                raise LookupError
            m = {
                k: field(b, k, k == "age")
                for k in (
                    "manufacturer",
                    "model",
                    "category",
                    "mode",
                    "position",
                    "device",
                    "condition",
                    "age",
                )
            }
            if m["condition"] not in ("normal", "suspect", "unknown"):
                raise ValueError("Choose normal, suspect or unknown")
            policy = field(b, "policy", True) or "v4_control"
            if policy not in ("v4_control", "v41_advisory"):
                raise ValueError("Unknown monitoring policy")
            item = dict(
                m,
                id=uuid4().hex,
                version=0,
                state="no_reference",
                schema=1,
                created=stamp(),
                policy=policy,
                orientation=field(b, "orientation", True),
            )
            sql(
                "INSERT INTO machines VALUES(?,?,?,?)",
                (item["id"], owner, dumps(item), time.time()),
            )
            return item
        if len(parts) < 2:
            raise LookupError
        if parts[0] == "analyses" and method == "GET":
            return self.analysis(owner, parts[1:])
        if parts[0] != "machines" or len(parts) > 3:
            raise LookupError
        mid = parts[1]
        row = sql("SELECT metadata FROM machines WHERE id=? AND owner=?", (mid, owner)).fetchone()
        if not row:
            raise LookupError
        meta = json.loads(row[0])
        version = meta["version"]
        if len(parts) == 2:
            if method == "DELETE":
                sql("DELETE FROM machines WHERE id=?", (mid,))
                return {"deleted": True}
            if method == "GET":
                return meta
            raise LookupError
        action = parts[2]
        advisory = meta.get("policy") == "v41_advisory"
        if action == "reference" and method == "GET" and version:
            data = sql(
                "SELECT reference FROM profiles WHERE machine=? AND version=?", (mid, version)
            ).fetchone()[0]
            return wav(np.frombuffer(data, dtype=np.float32))
        if method == "GET" and action == "history":
            return self.history(mid)
        if method == "GET" and action == "baseline":
            return [
                json.loads(r[0])
                for r in sql("SELECT data FROM profiles WHERE machine=? ORDER BY version", (mid,))
            ]
        if method != "POST":
            raise LookupError
        if action == "rollback":
            target = b.get("version")
            saved = {
                r[0] for r in sql("SELECT version FROM profiles WHERE machine=?", (mid,)).fetchall()
            }
            if (
                type(target) is not int
                or target not in saved - {version}
                or b.get("confirm") is not True
            ):
                raise ValueError("Confirm another saved baseline version")
            restored = self.profile(mid, target)
            meta.update(version=target, state=restored["state"])
            sql(
                "UPDATE machines SET metadata=?,touched=? WHERE id=?",
                (dumps(meta), time.time(), mid),
            )
            return meta
        if action == "enrollment":
            return self.enroll(meta, b)
        if action == "review" and advisory:
            clips = b.get("clips")
            if not isinstance(clips, list) or not 1 <= len(clips) <= 15:
                raise ValueError("Select 1–15 references")
            bank = {str(i): decode(c) for i, c in enumerate(clips, 1)}
            base = personal.enroll(bank, mode=meta["mode"])
            review = conditions.review(bank)
            if "center_db" not in base:
                review["state"] = base["state"]
            return dict(review, reviews=base["reviews"])
        if action != "analyze":
            raise LookupError
        if not version:
            raise ValueError("Insufficient baseline. Record references first.")
        if any(field(b, k) != meta[k] for k in ("mode", "device", "position")):
            raise ValueError("Incompatible operating conditions, device or position")
        audio = decode(b.get("clip"))
        profile = self.profile(mid, version)
        result = personal.analyze(profile, audio, mode=meta["mode"])
        if advisory and "conditions" in profile:
            result["capture_settings"] = capture_settings(b, 1)
            comparison = conditions.compare(profile["conditions"], conditions.describe(audio))
            result.update(
                conditions=comparison,
                policy="v41_advisory",
                orientation=meta.get("orientation", ""),
            )
        original = (
            result
            if version == 1
            else personal.analyze(self.profile(mid, 1), audio, mode=meta["mode"])
        )
        maps = result.pop("maps")
        observation = field(b, "observation", True)
        catalog = os.getenv("PULSECHECK_CATALOG")
        model_dir = os.getenv("PULSECHECK_MPNET")
        retrieval = "reviewed text"
        try:
            passages = load_catalog(Path(catalog)) if catalog else ()
            comparable = not result.get("conditions", {}).get("guidance")
            identity = (
                meta["manufacturer"],
                meta["model"],
                meta["category"],
                observation if comparable else "",
            )
            evidence = explain(*identity, passages)
            if model_dir and passages and not evidence["abstained"]:
                try:
                    evidence = explain(*identity, passages, semantic=offline_index(model_dir))
                    retrieval = "local MPNet ranking"
                except Exception:
                    # A missing model or a broken optional index must not block analysis.
                    logger.warning(
                        "Semantic ranking unavailable. It needs the backend 'semantic' extra and "
                        "PULSECHECK_MPNET set to a local model directory.",
                        exc_info=True,
                    )
                    retrieval = "reviewed text (semantic ranking unavailable)"
        except (OSError, ValueError, TypeError, KeyError):
            logger.warning("Manual catalog unavailable", exc_info=True)
            evidence = {"abstained": True, "reason": "Manual catalog unavailable"}
        evidence["retrieval"] = retrieval
        result.update(
            id=uuid4().hex,
            machine=mid,
            version=version,
            schema=1,
            created=stamp(),
            baseline_state=profile["state"],
            evidence_state=profile.get("evidence_state", profile["state"]),
            population_reference=None,
            original_score=original["score"],
            original_state=self.profile(mid, 1)["state"],
            observation=observation,
            explanation=evidence,
            mode=meta["mode"],
            device=meta["device"],
            position=meta["position"],
        )
        previous = [r for r in self.history(mid) if r["version"] == version]
        if any(r["sha256"] == result["sha256"] for r in previous):
            raise ValueError("Already analyzed this recording. Reopen it in history.")
        result["trend"] = trend([*previous, result])
        if advisory:
            event: Record = max(result["events"], key=lambda item: item["score"], default={})
            result["acoustic_evidence"] = dict(
                machine={k: meta[k] for k in ("manufacturer", "model", "category", "mode")},
                baseline_verified=profile["state"] == "verified",
                recording_quality=result["conditions"]["status"],
                event_count=len(result["events"]),
                dominant_band_hz=[event["low_hz"], event["high_hz"]] if event else None,
                change_db=event.get("change_db"),
                repetition_s=event.get("repetition_s"),
                recurring=result["trend"].get("recurring", False),
                uncertainty="Listening clues only. No verified mechanical cause.",
            )
        sql(
            "INSERT INTO scans VALUES(?,?,?,?,?)",
            (result["id"], mid, dumps(result), pack_map(maps["current_db"]), audio.tobytes()),
        )
        sql("UPDATE machines SET touched=? WHERE id=?", (time.time(), mid))
        return dict(result, maps=maps)

    def history(self, mid: str) -> list[Record]:
        return [
            json.loads(r[0])
            for r in self.db.execute(
                "SELECT summary FROM scans WHERE machine=? ORDER BY rowid", (mid,)
            )
        ]

    def profile(self, mid: str, version: int) -> Record:
        p: Record = json.loads(
            self.db.execute(
                "SELECT data FROM profiles WHERE machine=? AND version=?", (mid, version)
            ).fetchone()[0]
        )
        return p

    def enroll(self, meta: Record, b: Record) -> Record:
        clips = b.get("clips")
        if not isinstance(clips, list) or not 5 <= len(clips) <= 15:
            raise ValueError("Choose 5–15 distinct reference clips")
        repair = field(b, "repair", True)
        verified = b.get("verified") is True
        if verified and meta["condition"] != "normal" and not repair:
            raise ValueError("Document verified maintenance before marking this machine healthy")
        if meta["version"] and not verified:
            raise ValueError("Replacing a reference requires explicit verification")
        bank = {str(i): decode(c) for i, c in enumerate(clips, 1)}
        base = personal.enroll(bank, mode=meta["mode"], verified=verified)
        if base["state"] not in ("verified", "provisional"):
            return dict(state=base["state"], version=meta["version"], reviews=base["reviews"])
        review = conditions.review(bank)
        base["representative_id"] = review["medoid"]
        base["evidence_state"] = (
            "suspected_contaminated_reference"
            if not verified and meta["condition"] == "suspect"
            else base["state"]
        )
        if meta.get("policy") == "v41_advisory":
            base["capture_settings"] = capture_settings(b, len(bank))
            base["conditions"] = review["reference"]
            base["condition_review"] = review["state"]
            if (
                review["state"] != "sufficiently consistent"
                and base["state"] in ("verified", "provisional")
                and b.get("confirmed_position") is not True
            ):
                raise ValueError("Review the position and operating mode before confirming.")
        if base["state"] in ("verified", "provisional"):
            meta["version"] = self.db.execute(
                "SELECT COALESCE(MAX(version),0)+1 FROM profiles WHERE machine=?", (meta["id"],)
            ).fetchone()[0]
            meta["state"] = base["state"]
            base.update(
                created=stamp(),
                revision=meta["version"],
                repair=repair,
                device=meta["device"],
                position=meta["position"],
            )
            self.db.execute(
                "INSERT INTO profiles VALUES(?,?,?,?)",
                (meta["id"], meta["version"], dumps(base), bank[review["medoid"]].tobytes()),
            )
            self.db.execute(
                "UPDATE machines SET metadata=?,touched=? WHERE id=?",
                (dumps(meta), time.time(), meta["id"]),
            )
        return dict(state=base["state"], version=meta["version"], reviews=base["reviews"])

    def analysis(self, owner: str, p: list[str]) -> Any:
        row = self.db.execute(
            "SELECT s.summary,s.maps,s.audio FROM scans s JOIN machines m ON s.machine=m.id "
            "WHERE s.id=? AND m.owner=?",
            (p[0], owner),
        ).fetchone()
        if not row:
            raise LookupError
        r = json.loads(row[0])
        if len(p) == 1:
            return dict(r, maps=unpack_maps(row[1], self.profile(r["machine"], r["version"])))
        if len(p) == 2 and p[1] in ("events", "explanations", "report"):
            return {"events": r["events"], "explanations": r["explanation"], "report": r}[p[1]]
        if len(p) != 3 or p[1] != "audio":
            raise LookupError
        if p[2] == "reference":
            data = self.db.execute(
                "SELECT reference FROM profiles WHERE machine=? AND version=?",
                (r["machine"], r["version"]),
            ).fetchone()[0]
            return wav(np.frombuffer(data, dtype=np.float32))
        audio = np.frombuffer(row[2], dtype=np.float32)
        if p[2] == "original":
            return wav(audio)
        r["maps"] = unpack_maps(row[1], self.profile(r["machine"], r["version"]))
        if p[2].startswith("filter-"):
            _, strength, event_id = p[2].split("-", 2)
            return wav(preview(audio, r, event_id, intensity=float(strength) / 100))
        return wav(personal.listen(audio, r, event_id=None if p[2] == "enhanced" else p[2]))
