# PulseCheck V4.1 | Results for Jesus Castro

**Use the guided workflow for research. Keep automated fault decisions disabled.** The most important finding is that recording conditions can dominate the signal. A 6 dB decrease made the raw research rule flag every healthy recording in the gain experiment. Correcting all gain differences hid many faults. The guided workflow now asks people to check placement and preserves both measurements.

## Matched results

AUC describes ranking, not the chance that a particular asset is faulty. The model comparison below concerns the V4 envelope benchmark, separate from the application's listening maps. M12 averages envelope and nearest Welch distances, then subtracts half the typical reference-bank distance. The prespecified comparison uses 1,248 unique recordings from six previously studied MIMII units, five enrollment draws each. The independent reviewer reproduced all 6,240 M12 scores from raw clips. Each cutoff was selected on the other five units, then applied unchanged for both errors. Paired intervals resample whole machines. Narrow sample coverage limits inference.

| Measure | V4 | M12 | Absolute change | Relative change | Target and decision |
|---|---:|---:|---:|---:|---|
| ROC-AUC | .8867 | .9046 | +.0178 | +2.0% | .920 missed |
| PR area by average precision | .8985 | .8940 | −.0045 | −0.5% | Lower |
| Worst AUC | .7771 | .7339 | −.0432 | −5.6% | .820 missed |
| False alarms | 6.54% | 5.49% | −1.05 points | −16.0% | ≤5% missed |
| Missed faults | 49.67% | 47.93% | −1.73 points | −3.5% | ≤20% missed |
| Sensitivity | 50.33% | 52.07% | +1.73 points | +3.4% | ≥80% missed |
| Specificity | 93.46% | 94.51% | +1.05 points | +1.1% | ≥95% missed |
| Coverage | 100% | 100% | 0 | 0% | All matched queries scored |
| Enrollment | 5 × 10 s | 5 × 10 s | 0 | 0% | 1–3 not justified |

The 95% interval for AUC change is −.0450 to +.0817. The false-alarm difference spans −7.16 to +3.12 percentage points and the miss difference spans −15.50 to +9.47. No reliable improvement is established. [Paired results and uncertainty](../../experiments/v41/validation.json) include unit, family, draw, classification and partial AUC metrics. [Independent protocol](../v41/validation.md) and [component study](../v41/enrollment.md) explain selection.

**Independent confirmation remains blocked.** Independent recomputation checks arithmetic. It cannot make inspected machines new again. DCASE remains sealed. The original Phase 1 unfamiliar-machine requirement is still open.

## Separate event challenge and application costs

| Matched comparison | V4 | V4.1 | Difference | Decision |
|---|---:|---:|---:|---|
| Event precision | 79.13% | 31.42% | −47.71 points | Below 85% |
| Event recall | 62.04% | 35.49% | −26.55 points | Below 80% |
| Event F1 | .696 | .333 | −.362 | Reject fusion |
| Healthy clips highlighted | 23/60 | 60/60 | +37 clips | Reject fusion |
| −6 dB raw vs fully compensated false alarms | 100% | 7.10% | −92.90 points | Compensation misses 80.83% of faults |
| 15 s local service warm median | 149.7 ms | 179.9 ms | +30.2 ms | VM only, below 3 s locally |
| Python peak allocations | 12,789,307 B | 12,792,197 B | +2,890 B | Separate tracing call |
| Required neural model download | 0 | 0 | 0 | Both local paths use DSP |

The event comparison uses 324 new synthetic trials. The earlier 180-event development set produced .932 fusion F1, but the detector failed on different background noise. The gain row compares experimental scoring paths on one reference draw. Service timings compare the actual control and advisory API on identical seeded input, with in-memory SQLite, five warm calls after the first call, excluding HTTP and display. They do not time M12 or establish a phone result. [Service evidence](../../experiments/v41/latency.json).

## Twelve workstreams and evidence

The lead coordinated three workers in waves on a shared integration branch. These are responsibilities, not twelve simultaneous processes.

| Role | Delivery and recommendation |
|---|---|
| 01 Acquisition | [Inventory and licensing](../v41/data.md). Verified 8,418 MIMII DUE recordings, 4,209 per family. 6,018 training and 2,400 test. No silent, rail-clipped or duplicate files reported. No exact or near-duplicate candidates against the 3,840 earlier clips checked. No bulk HAASD ingestion without clear rights and semantics. |
| 02 Enrollment | [Grid and contamination study](../v41/enrollment.md). Adaptive 3.17 clips improved worst ranking while missing 54.47% of faults. Keep five. |
| 03 Learned distances | [Embedding replay](../v41/metric.md). BEATs plus envelope reached .9142 on six units, the strongest primary five-draw ranking tested. It missed 48.73% under the secondary cutoff policy. No new encoder training or licensed model distribution. |
| 04 Domain change | [DUE section 00](../v41/domain_due.md). Source to target AUC .5002 to .5975 fan, .6497 to .6160 pump. Fewer than five suitable target references per section. Treat 800 queries as descriptive only. [Simulations](../v41/enrollment.md) are separate. |
| 05 Microphone | Same-setup prompts, browser settings where supported, advisory gain and residuals. Test actual devices before accepting a gain correction. |
| 06 States | [Operating-state study](../v41/states.md). Clustering left 50.18% of queries with unknown segments. Retain user-selected operating mode. |
| 07 DSP | [Signal processing](../v41/events.md) and [independent event audit](../v41/localization_audit.md). Keep V4 playback. RPM-based order tracking requires speed labels. |
| 08 Calibration | [Threshold transfer](../v41/calibration.md). Secondary higher-quantile rule yielded 38.43% misses and 6.27% false alerts for robust scaling. The primary ceiling rule gave 37.90% and 6.36%. No passing policy. Repeat aggregation is simulated. |
| 09 Validation | [Frozen protocol](../v41/validation.md). Historical agreement within 1e−8 and no candidate replay discrepancy. Insufficient independent units. |
| 10 Customer UI | V4.1 guided workflow, placement photo, live level prompt, pre-save checks, state timeline, reference audio, technical view and charts. Existing records retain V4.0. Chrome tested with synthetic WAV files, keyboard entry, denied mic, incorrect mode, history and deletion. |
| 11 Documentation retrieval | [Real-source study](../v41/manuals.md). Ten public Grundfos documents screened. Three exact supported cases, three correct citations, thirteen appropriate abstentions. No live model generation or reviewed customer catalog delivered. |
| 12 Browser | [Local performance](../v41/browser.md). Browser DSP warm 27.5 ms per synthetic 15 s fixture. FP32 V2 graph 262,408 bytes. Device and network results unknown. |

## Architecture and reproduction

The browser collects optional user-selected photo guidance locally and sends bounded WAV clips to the loopback API. The API checks ownership, device and mode, runs shared DSP, retains original and current references separately and saves structured evidence in SQLite. Guided mode adds conditions metadata and a review endpoint. Unreviewed evidence cannot establish a diagnosis. The optional local semantic bridge remains alongside keyword ranking. No customer audio is sent to external AI. The [V4 local contracts](../v4/architecture.md) remain relevant.

The target host is a loud VM. Capture from a client device near the machine. Background noise can invalidate comparisons. Verify HTTPS and host capability before remote use. For trusted local development run `uv run python -m app.server` and visit http://127.0.0.1:8765/. Select V4.0 for the control or V4.1 for guidance on registration. Follow [setup and privacy notes](../../README.md).

Run `uv run python scripts/tasks.py check` and `uv run python scripts/tasks.py build`. With the environment active and local browser exports installed, `node tools/research/v4_smoke.cjs` runs the temporary app workflow. Run `uv run python -m experiments.v41.latency` for the service benchmark. For research, build the [cache and study](../v41/enrollment.md) first. Then follow the [registry](../../experiments/v41/registry.json) commands in the workspace environment and rebuild the index with `uv run python -m experiments.v41.registry`. Entries link to shared results. Null memory or timing values mean unmeasured. E025 and E038 are blocked. Some other entries are limited probes, not complete validations. Reruns refresh tracked summaries and timing.

Recovery tag pulsecheck-v4.0-final points to 12878d1. Guided application commit bb76769 is on feature/pulsecheck-v4.1. See [progress](../v41/progress.md), [handoff](../../handoff.md) and [action log](../action-log.md) for the integration path. No production release.

## WHAT JESUS SHOULD INVESTIGATE FOR V4.2

1. Collect healthy references on separate days with recorded gains, device, distance, load and orientation. The full gain correction concealed faults. Ask technicians which loudness changes are meaningful.
2. Validate robust distances and partially pooled calibration on new equipment. Compare uncertainty by machine and the cost of missed faults against a predeclared false-alert budget. Avoid choosing thresholds on customer test recordings.
3. Prioritize a background-aware short-event detector and blinded listener labels. The independent event test reversed the development result. Add independently licensed room, speech and music disturbances.
4. Obtain verified machine and session IDs, paired repair evidence and reliable shaft-speed measurements. Review the official MIMII DUE metadata with its maintainers and inspect the rights for additional HAASD signals before any use. Collect new consented examples where public datasets lack this information.
5. Test the guided screen on physical phones. Decide whether customers will accept five recordings, which manuals can be reviewed, and what error rate permits an alert. Use the [field guide](../v41/field-testing.md).
