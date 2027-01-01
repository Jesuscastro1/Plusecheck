"""Common comparison of every V4.2 healthy-only score cache against M12.

One operating rule (evaluate.threshold: other units' healthy scores, 5% budget).
No target labels enter cutoffs. Primary = original 5 draws; 30/100 are secondary.
"""

import json
import sys

import numpy as np

from experiments.v42 import evaluate as ev
from experiments.v42.common import ROOT, dataset

SOURCES = ("baseline", "distances", "states", "temporal", "calibration", "dsp", "ensemble")
GATES = dict(auc=0.920, worst_auc=0.820, fpr=0.05, fnr=0.20, recall=0.80)


def gates(m):
    return dict(
        auc=m["auc"] >= GATES["auc"],
        worst_auc=m["worst_auc"] >= GATES["worst_auc"],
        fpr=m["fpr"] < GATES["fpr"],
        fnr=m["fnr"] <= GATES["fnr"],
        recall=m["recall"] >= GATES["recall"],
    )


def run(draws):
    _, y = dataset()
    scores = {}
    for src in SOURCES:
        with np.load(ROOT / f"{src}{draws}.npz") as z:
            scores |= {f"{src}:{k}": z[k].astype(np.float64) for k in z.files}
    control = ev.evaluate(y, scores["baseline:M12"])
    out = {}
    for name, s in scores.items():
        r = ev.evaluate(y, s)
        m = r["macro"]
        out[name] = dict(
            macro={
                k: m[k]
                for k in (
                    "auc",
                    "worst_auc",
                    "fpr",
                    "fnr",
                    "recall",
                    "pauc5",
                    "ap",
                    "worst_fpr",
                    "worst_recall",
                    "recall_at_5",
                )
            },
            units={
                u: {k: v[k] for k in ("auc", "fpr", "fnr", "confusion")}
                for u, v in r["units"].items()
            },
            gates=gates(m),
            paired_vs_M12=ev.paired(control, r),
        )
    return out


def main(argv):
    results = {}
    for draws in [int(a) for a in argv] or [5, 30, 100]:
        res = run(draws)
        results[str(draws)] = res
        ranked = sorted(
            res, key=lambda n: ev.order(res[n]["macro"] | {"adjusted_fnr": res[n]["macro"]["fnr"]})
        )
        print(f"\n== draws {draws}  (gate pass = all five)")
        print(f"{'method':34s} {'AUC':>6s} {'worst':>6s} {'FPR':>6s} {'FNR':>6s}  pass")
        for n in ranked[:15] + ["baseline:M12"]:
            m, g = res[n]["macro"], res[n]["gates"]
            print(
                f"{n:34s} {m['auc']:.4f} {m['worst_auc']:.4f} {m['fpr']:.4f} {m['fnr']:.4f}"
                f"  {sum(g.values())}/5"
            )
    (ROOT.parent.parent / "experiments/v42/comparison.json").write_text(
        json.dumps(results, indent=1)
    )


if __name__ == "__main__":
    main(sys.argv[1:])
