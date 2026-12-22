# PulseCheck V4 | December 21, 2026

**Decision: use the local prototype for supervised listening and research only.** It can compare a machine to its own recordings. None of the methods studied on all six machines met the four proposed targets together. No diagnostic, maintenance or release decision should depend on its output.

The V4 brief authorized personalized research independently of Phase 1. The historical [unfamiliar-machine gate](attempt4/results.md) stays open. Without enrollment, Attempt 2 scored .337 on fan 06 and .358 on pump 06. Attempt 4 BEATs on pump 04 moved from .346 without references to .950–.981 with five references. Those are historical results on inspected equipment. DCASE confirmation was kept sealed. No new zero-shot or independent field result is claimed.

## What the numbers mean

AUC measures how often the system ranks a faulty recording above a healthy one. Random ranking gives .50. The false alarm and miss columns answer a different question. For each machine, researchers set the alert cutoff using the other five development machines, then measured it on that machine. These remain exploratory because the six units have influenced prior experiments.

| Five healthy references | Average AUC | Worst machine | False alarms | Missed faults |
|---|---:|---:|---:|---:|
| Proposed targets | ≥.900 | ≥.800 | ≤5% | ≤20% |
| Current map score | .7921 | .5505 | 5.83% | 63.10% |
| Median spectrum distance | .8820 | .6453 | 6.02% | 51.57% |
| Amplitude envelope | .8867 | .7771 | 6.54% | 49.67% |
| Nearest Welch spectrum | .8726 | .6221 | 5.56% | 56.47% |
| Relative volume | .8694 | .6573 | 7.31% | 46.43% |

The [primary benchmark](v4-development.md) used 1,248 distinct recordings, six machines and five enrollment draws. All 30 primary enrollments passed, with no query rejections. The map score exceeded raw query volume (.673 AUC). Its machine-level bootstrap interval was .658–.934. Repeated draws do not add machines. At the single development-fitted cutoff, sensitivity was only 36.4% with 5% false alarms. See [cutoff transfer](v4-thresholds.md), [five-draw controls](v4-controls.md) and the [frozen protocol](v4-validation.md).

### What a highlighted sound means

The screen draws an outline around a local change based on a different rule than the recording score. On draw zero the screen highlighted at least one sound on 271/648 healthy and 424/600 faulty recordings. Cutting the level in half raised the healthy count to 552/648. Adding simulated 20 dB signal-to-noise Gaussian noise gave 278/648. No clips were rejected. These are [measured screen-rule counts](../../experiments/v4/preview.json), not localized mechanical labels. Do not interpret a highlighted event as a warning or silence as evidence of safety.

## Workstream decisions

| Role | Delivered and evaluated | Decision |
|---|---|---|
| 1. Enrollment | [Profiles](v4-audio.md), [size and duration](v4-sweep.md), [feature controls](v4-features.md) | Five 10-second clips are a practical starting point. Median spectrum AUC reached .8884 with ten 10-second clips and .8922 with fifteen on only four complete draws. No optimal duration established. |
| 2. Localization | Signed and scaled maps, event groups, period estimates and [injected signal tests](v4-events.md) | 70/180 temporal matches, 70.7% precision, 38.9% recall. A 64 ms analysis window misses very brief impacts under the overlap rule. |
| 3. Listening | Original, processed, reference and excerpt playback. Eighteen reproducible example WAVs remain local. | No clipping in synthetic tests. Every tested target lost some energy. No blinded listening evidence. |
| 4. Models | [Archived comparisons](v4-models.md) and [seven combinations](v4-hybrid.md) | On fan and pump 04 only, spectral median .9635, spatial encoding .9545, best spectral plus CNN mixture .9502. The mixtures use cosine distances. Keep the simpler control. No new training. |
| 5. Manuals | [Architecture adapter](v4-manuals.md) and [seven synthetic cases](v4-manual-eval.md) | Three correct citations, five appropriate abstentions. Recall@5 1.00, precision@5 .30, MRR 1.00. No validation on real manuals or live neural retrieval. |
| 6. History | Original, revised and current profiles, maintenance notes, trends and [drift simulation](v4-drift.md) | Fixed and verified references flagged 18/25 rising scans. Automatic adaptation flagged zero. Preserve the original. |
| 7. Backend | [Local API and storage](../v4/architecture.md), ownership checks, retention, deletion and reports | Local tests passed. No public deployment. |
| 8. Frontend | [Registration through report](v4-ui.md) with onboarding for suspected faults | Muted Chrome passed on synthetic WAVs at 390 and 1280 px. No physical microphone, accessibility audit or phone test. |
| 9. Validation | Split audit, paired query checks and machine-level summaries | Proposed alert targets failed. Confirmation remains blocked by independence checks and candidate readiness. |
| 10. Browser | [Sixteen archived runtime configurations](v4-browser.md) | Warm fixture calls 5.5–41.85 ms. Prefer FP32 with WASM fallback. No model is shipped to the client. |

The envelope led clean statistical comparisons on average. In a separate draw-zero test, contaminating two of five references with an artificial tone reduced its AUC from .8991 to .8015, while nearest Welch moved from .8795 to .8785. Loudness normalization did not reliably help. Preserve raw signals and compare both approaches on fresh sessions. There is no validated preprocessing winner. Other pretrained encoders, cycle alignment, realistic background speech and music, device differences, physical loads and independent repair records remain untested in V4.

## Reproduction and handoff

The target VM is loud. Record on the client device close to the machine, reduce competing noise, and verify host capability and HTTPS before remote capture. On a trusted local computer follow [setup](../../README.md), run `uv run python -m app.server` and open http://127.0.0.1:8765/. No internet service is required for analysis. The app does not send audio to a hosted model. Manufacturer sources must be authorized and reviewed. The optional neural ranking bridge was mock-tested only. No external generation, automatic document discovery or customer-specific source collection was attempted.

Run `uv run python scripts/tasks.py check` and `uv run python scripts/tasks.py build`. The new static client is separate from the TypeScript scaffold. With local Playwright Core in .cache/exports/node_modules and Chrome installed, activate the workspace environment and run `node tools/research/v4_smoke.cjs`. This starts a temporary loopback app using synthetic data. The final VM test took 564 ms from submitting a ten-second sample to the displayed event. The earlier three-map run took 356 ms. These single observations do not establish the 15-second phone target.

The [registry](../../experiments/v4/README.md) records commands and caveats. Pre-V4 recovery tag pulsecheck-pre-v4 points to b723652. Prototype commit 71b10aa is on feature/pulsecheck-v4-personalized-monitoring. Use git log for the subsequent evidence commit. The local artifact inventory covers 33,179 files. A checksum does not provide a second copy of an excluded asset.

## WHAT JESUS SHOULD INVESTIGATE NEXT

1. **Can users repeat the same microphone position and gain?** Halving the gain more than doubled healthy highlights. Bring paired recordings, device settings, measured distance and orientation for the same machine on separate days.
2. **Which false alarms would customers tolerate?** Even the strongest five-draw method missed about half the faulty recordings. Ask maintenance staff how often they scan and how many false calls per month are acceptable. Bring independently confirmed before-and-after repair histories.
3. **Do ten healthy clips justify twice the effort?** Compare five and ten across independent sessions. Bring session identifiers and time spent collecting references. Follow the [field plan](../v4/field-testing.md).
4. **Can manuals explain what listeners actually hear?** Bring authorized manuals, exact model numbers, page locations and technician-reviewed symptom terms. Synthetic retrieval checks cannot establish real citation quality.
5. **Can shorter windows recover impacts without flooding the screen?** Benchmark multi-resolution time-frequency analysis with held-out injection patterns, then use blinded, volume-matched listening. Keep human labels separate from algorithm output.
