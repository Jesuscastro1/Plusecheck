"""Build the tracked V4.1 index from result records. Does not run experiments."""

import json
from pathlib import Path

HERE = Path(__file__).parent
SERIES = [
    (9, "validation", "Reproduce archived V4 envelope"),
    (1, "data", "Check DUE identity, integrity and overlap"),
    (2, "study", "Reduce reference count without losing sensitivity"),
    (2, "study", "Shorter reference and query durations"),
    (2, "study", "Stop after three or four consistent references"),
    (2, "study", "Corrupt 0, 1, 2 or 4 of ten profiles"),
    (2, "study", "Robust scaled distances vs median envelope"),
    (3, "metric", "Source-estimated distance scaling"),
    (3, "metric", "Healthy embedding prototypes"),
    (3, "metric", "Frozen BEATs distances"),
    (5, "robustness", "Broadband gain from -12 to +12 dB"),
    (5, "robustness", "Screen recording conditions without excluding difficult queries"),
    (5, "robustness", "Median gain subtraction vs raw"),
    (4, "robustness", "Simulate environmental response and automatic gain"),
    (4, "domain_due", "Transfer fixed envelope to DUE section 00 only"),
    (6, "states", "Identify candidate acoustic regimes"),
    (6, "states", "Compare references from similar regimes"),
    (7, "events", "Compare STFT resolutions"),
    (7, "events", "Screen high-kurtosis bands"),
    (7, "events", "Envelope modulation peaks"),
    (7, "events", "Select envelope band by kurtosis"),
    (7, "events", "Haar transient timing"),
    (7, "events", "Cepstral periodicity"),
    (7, "events", "Harmonic energy"),
    (7, "events", "Test RPM-normalized order features"),
    (9, "localization_audit", "Transfer short-event detector to new backgrounds"),
    (7, "events", "Wiener suppression"),
    (7, "events", "Spectral subtraction"),
    (8, "calibration", "Global threshold transfer"),
    (8, "calibration", "Reference-conditioned thresholds"),
    (8, "calibration", "Partial reference centering"),
    (8, "calibration", "Repeat confirmation and severe single events"),
    (11, "manuals", "Exact model citations and abstention"),
    (12, "browser", "Compare browser cost and numerical agreement"),
    (3, "metric", "Combine neural and envelope distances"),
    (2, "study", "Remove components from M12"),
    (9, "validation", "Independently replay frozen candidate"),
    (9, "validation", "Confirm on unseen physical machines and sessions"),
]
COMMANDS = {
    "data": "python -m tools.research.v41_data --compare-mimii",
    "browser": "node tools/research/v41_browser.cjs",
    "validation": "python -m experiments.v41.validation --candidate .cache/v41/candidate.jsonl",
    **{k: f"python -m tools.research.v41_{k}" for k in ("events", "manuals", "metric")},
}
BLOCKED = {
    25: "No aligned speed or tachometer measurements",
    38: "No verified independent session and physical-machine split",
}


def records():
    for n, (agent, key, hypothesis) in enumerate(SERIES, 1):
        source = HERE / f"{key}.json"
        data = json.loads(source.read_text(encoding="utf8"))
        if key == "localization_audit":
            data.update(
                dataset_version="Independent synthetic plus MIMII healthy controls",
                split="324 synthetic trials and 60 inspected healthy clips",
            )
        if key == "domain_due":
            data.update(dataset_version="MIMII DUE 1.01", enrollment="5 source training clips")
        if key == "validation":
            data.update(
                runtime_s=data.get(f"E{n:03d}", {}).get("runtime_s"),
                split="Development comparison, independent confirmation sealed",
            )
        command = COMMANDS.get(key, f"python -m experiments.v41.{key}")
        yield dict(
            id=f"V41-E{n:03d}",
            agent=agent,
            hypothesis=hypothesis,
            status="blocked" if n in BLOCKED else "exploratory",
            blocker=BLOCKED.get(n),
            artifact=source.name,
            baseline=data.get("baseline", "V4 control or matched reference in linked evidence"),
            configuration=data.get("configuration", key),
            input_commit=data.get("git_commit", data.get("git_base", "12878d1")),
            dataset=data.get("dataset_version", data.get("dataset", "MIMII +6 dB development")),
            split=data.get("split", "Attempt 4 development IDs 00, 02, 04"),
            enrollment=data.get("enrollment", "5 normal clips, study sweeps 1–15"),
            seed=data.get("seed", "fixed folds, supplemental 4100–4129"),
            training=data.get("training", "No fit on evaluation queries"),
            scoring=data.get("scoring", hypothesis),
            threshold=data.get(
                "threshold",
                "Other five units, 5% healthy ceiling"
                if key in ("study", "robustness", "validation")
                else "See companion record or not applicable",
            ),
            runtime_s=data.get("runtime_s", data.get("seconds")),
            memory_mb=data.get("memory_mb"),
            reproduce=None if n in BLOCKED else command,
            recommendation=data.get(
                "recommendation", "Research only. See linked study and report."
            ),
        )


if __name__ == "__main__":
    HERE.joinpath("registry.json").write_text(json.dumps(list(records()), indent=2) + "\n")
