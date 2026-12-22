# Phase 2.1 corrections

All results below are exploratory development measurements. Confirmation stays sealed and Phase 1 remains open. The [plan](phase-2.1-plan.md) separates historical diagnosis from selection.

**Decision. Keep the spectral baseline for recording comparisons and DN4-16 as an experimental event comparator.** No corrected learned score exceeded top-5% MAD. No system reached reliable event localization. The new protocol supersedes 196 unstarted legacy cells. All 92 historical fits are retained separately. The 37 configurations include every original registry family (FFT2048 corresponds to B3) under the changed selection protocol, with 666 corrected fits and 18 additional diagnostic trajectories.

## Legacy controls and Fix 10

The 92nd fit completed at epoch 84, V3.2 pump 00 seed 42 AUC .52593. No later legacy fit started. Original files remain under ml/artifacts. No verified numerical defect so far. F8 padding already covers the tail. [Original screen inventory](../../experiments/phase-2.1/screen.csv) and [per-recording baseline scores](../../experiments/phase-2.1/floor.csv).

| Unit | RMS | MAD mean | MAD top 5% | MAD p95 |
|---|---:|---:|---:|---:|
| Fan 00 | .694 | .609 | .623 | .638 |
| Fan 02 | .324 | .579 | .602 | .619 |
| Fan 04 | .964 | .823 | .966 | .874 |
| Pump 00 | .674 | .975 | .954 | .970 |
| Pump 02 | .927 | .701 | .826 | .726 |
| Pump 04 | .452 | .385 | .247 | .263 |

Raw channel-zero RMS and absolute per-bin deviation from the 648 healthy source recordings divided by median absolute deviation (floor 1e-6), 64 bins, all time-frequency cells. Top 5% macro .703 beats all five complete legacy models including V3.0 (.663), but collapses on pump 04. Fix 10 prediction supported. This does not establish performance on new machines.

## Fix 3

Prediction of a single short-screen seed rejected. There were 16 architectures/configurations, 64 fits, three seeds each on V2 and V3.1 and one seed each elsewhere. Across six units, seed 42/1337/2026 short V2 means were .640/.661/.626 and long .512/.499/.570. One lucky seed cannot explain this. Training size changed from 64 to 648 and validation from 16 to 216. The effect of epoch alone is inconclusive from archived best weights. See the completed diagnostic replay below.

## Evidence by question

- [F1 and F2 spectral audit](phase-2.1-spectral.md) covers filter support, variance, sign, label, loudness, flatness and diagnostic recalibration.
- [F4 through F10 event audit](phase-2.1-events.md) covers the production loader, in-band power, oracle resolution, operating points, tail, spill and MAD localizer.
- [F11 registration](phase-2.1-plan.md) separates synthetic selection from target evaluation. [F12 and detection comparisons](phase-2.1-comparison.md) include paired intervals.
- [Dense controls](phase-2.1-dense.md), [source studies](phase-2-research.md), [event comparisons](phase-2.1-localization.md) and [guidance](phase-2.1-user-guidance.md).

Use the existing research environment from the repository root. Run tools/research/floors21.py, trajectory21.py (CUDA), data21.py, check21.py and run21.py --device cuda in that order for detection and localization fits. Run compare21.py and localization21.py for aggregation. The optional ONNX environment supports dense21.py --trained. Generated caches, checkpoint files and WAVs stay local. Each run records the ordered training paths, selection paths, calibration paths and frozen feature configuration. Only resume unchanged code and inputs.

### Diagnostic replay result

[Epoch curves](../../experiments/phase-2.1/trajectories.png) and [90 observations](../../experiments/phase-2.1/trajectories.csv). Every historical validation loss through its original stopping point reproduced exactly. The diagnostic replay continued to 100 under fixed settings.

| Epoch | 5 | 10 | 20 | 40 | 100 |
|---|---:|---:|---:|---:|---:|
| Macro AUC | .460 | .481 | .507 | .530 | .524 |
| Healthy validation loss | .306 | .297 | .290 | .285 | .281 |
| Cells peaking here | 1 | 3 | 4 | 4 | 6 |

Exploratory F3A evidence is mixed. Five of eighteen cells did better at 5 than 100. The small late decline despite falling loss warrants caution, but a general early peak followed by degradation is rejected. F3B as a single lucky seed is rejected. Training set size, optimization steps and feature statistics still differ from the short screen. Curves never chose checkpoints.

### F1 intervention verdict

Under the same synthetic-selection protocol, V2-64 scored .4815 and Raw128 .3703. Raising the cutoff to 50 Hz gave .3701, 100 Hz gave .4178, doubling FFT gave .3790 and removing filters 2/3 gave .3747. Dropping packed the remaining rows and excluded two trailing zero rows from loss and scoring. The standard-deviation floor changes zero cells so it is algebraically identical. At 100 Hz the supported improvement was +.048 [.031, .064], recovering 43% of the matched gap. The main proposed explanation is rejected. The 64-bin 100 Hz control scored .4861, leaving a resolution regression of -.068 [-.091, -.044]. Historical .527 and .447 use a different stopping rule and cannot serve as denominators here. See [all paired differences](phase-2.1-comparison.md).

### F12 matched attribution

Exploratory paired results, all 18 cells per row. Common recording baselines are RMS .673 and MAD mean/top 5%/p95 .679/.703/.681. No step exceeds the strongest baseline. The archived V3.1 result cannot be attributed to any one change.

| Step | Mean AUC | Paired difference and 95% interval | Conclusion | Defect |
|---|---:|---|---|---|
| V2 | .481 | reference | control | none confirmed |
| 100 Hz, 64 bins | .486 | +.005 [-.009,.019] | inconclusive | none confirmed |
| 128 bins | .418 | -.068 [-.091,-.044] | regression | none confirmed |
| BatchNorm | .586 | +.168 [.152,.185] | supported improvement | none confirmed |
| Wider final stage | .657 | +.071 [.058,.085] | supported improvement | none confirmed |
| 1x1 neck | .526 | -.132 [-.148,-.115] | regression | none confirmed |

DN1 mean AUC .606 beats V2 by .124 [.099,.150], yet the healthy-calibrated p99 event rule yields 4.125 clean false alarms per minute versus .375. Synthetic selection and higher event recall do not establish usability.


## Dense versus spatial and cost

- **Supported improvement in recording AUC with the same encoder architecture.** DN5-8/16/32 added .139 [.116,.163], .143 [.119,.167] and .124 [.104,.145] over V2. The new neck changes both mixing and compression. V2 has 65,001 parameters, DN1 185,688 and Slim 68,440. Slim exceeded V2 by .131 [.106,.157].
- **Mixed at equal latent count.** P3/P4/P5/P6 compress the original spatial channels into two frequency regions by averaging over time and half the frequency axis, repeating on decode. Dense minus pooled AUC at 4 values was +.006 [-.015,.027], at 8 -.030 [-.047,-.012], at 16 +.031 [.013,.050] and at 32 -.022 [-.043,-.001]. Layers and input resolution still differ. Unmodified C3-C6 comparisons are in the paired CSV.
- **No measurable detection gain over the strongest floor.** Across 111 corrected model and score combinations, P4 top 5% reached .7008 versus .7032 MAD, paired difference -.0024 [-.0218,.0176]. P4's weakest unit averaged .231. The model rankings are exploratory, with no adjustment for multiple comparisons.
- **Promising but inconclusive short-event result.** DN1 64 ms recall .205 exceeded V2 .184 and DN3-32 .152, at higher false alarm rates. DN4-16 reached .270 and overall eligible F1 .280 versus MAD .105 and .155. DN4-16 still missed 1,145 of 1,482 eligible presentations, counting repeated seeds. DN1 band IoU .092 and in-band squared heat .521 exceeded V2 .046 and .478. No evidence here of generally broader dense spill. Compare operating points cautiously because clean alarm rates differ.
- **Measured compute.** [CPU efficiency](../../experiments/phase-2.1/efficiency.csv) uses 20 timed calls after three warmups, one thread, a ten-second fan 00 feature fixture and seed 42 weights. Includes normalization, map merging and score calculation. Excludes decoding, DSP extraction and event grouping. Divide AUC above .5 and eligible F1 by median milliseconds. MAD leads both at .408 ms. Slim leads learned methods on both ratios at 1.523 ms but gives 2.75 clean alarms/min. DN4-16 takes 2.349 ms with 1.208 alarms/min, DN5-16 takes 8.409 ms with .458. Timings are host observations. No physical phone measurement or listening judgment is implied.

## Audit trail

Consult the [pre-registration](phase-2.1-plan.md), [predictions and command history](../action-log.md) and [raw tables](../../experiments/phase-2.1). F11 replaced loss-only selection with a synthetic proxy. The observed V2 change .527 to .481 and V3.1 change .408 to .526 also involve changed budget or preprocessing, so causal attribution to selection alone is inconclusive. Checkpoint choices in all 666 fits matched earliest peak proxy AUC. Each has a local checkpoint, 208 test scores and 232 event rows. No failure probabilities, diagnosis or confirmatory scores were produced.
