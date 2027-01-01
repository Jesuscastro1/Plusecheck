# V4.2 development report, December 23, 2026

The frozen protocol remains the plan. Keep M12 as a research control. No candidate passed the five thresholds. Neither the application nor the Phase 1 gate changes.

| Primary five draws | Mean AUC | Lowest AUC | False alarms | Missed faults |
| --- | ---: | ---: | ---: | ---: |
| M12 | .9046 | .7339 | 5.49% | 47.93% |
| Median-centered M12 | .8769 | .7100 | 7.53% | 64.87% |
| Mean squared distance to normalized BEATs references | .8999 | .6546 | 12.69% | 55.37% |
| One-class kernel ridge on five BEATs references | .9078 | .6862 | 5.65% | 41.20% |
| Linear student trained on five paired spectra and embeddings | .7094 | .5024 | 9.10% | 76.27% |

Adding or subtracting 6 dB on both cached query spectra drove M12 false alarms to 100% at unchanged source thresholds. Median subtraction removed the shift but lost useful information. This models ideal gain only. Clipping, automatic gain control, microphone response and real domain shifts remain untested.

The kernel model missed 6.73 percentage points fewer faults than M12, with a descriptive paired 95% interval from 28.60 points fewer to 10.17 more across six units. Fan 00 fell to .6862 AUC. Miss rates remained 41.75% and 40.41% on 30 and 100 draws. Repeated banks do not add independent machines. The student predicts centered teacher features from log Welch power and scores distance to the reference mean. Enrollment still needs the cached teacher. No new encoder was trained.

## Reproduction and scope

With the verified V4.1 feature and embedding caches and V4.2 comparison score files present, run these modules in order.

    python -m experiments.v42.gain
    python -m experiments.v42.transfer
    python -m experiments.v42.audit_scores

The audit reproduced per-unit confusion matrices and per-unit and macro AUC, false alarm and miss rates for 277 prior and nine new method/draw combinations using independent rank and cutoff calculations. Local count archives store TN, FP, FN, TP per draw. The six gain scenarios are separate stress tests. See gain.json and transfer.json for unit and family results. The audit does not certify raw provenance, teacher pretraining, independent sessions, field accuracy or mobile resource use. DCASE stayed sealed.
