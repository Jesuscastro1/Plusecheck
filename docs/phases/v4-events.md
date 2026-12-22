# V4 synthetic event and listening controls

Run python tools/research/v4_events.py from the workspace to refresh experiments/v4/events.json and 18 float WAVs under ignored .cache/v4-synthetic. Each class has an original mixture, processed preview and isolated known injection for the first +10 dB case. Use low listening volume. These are generated signals, not customer recordings. The recorded Git hash identifies the pre-V4 checkpoint only. The new script and DSP changes are required for reproduction.

Five independent 5 s white noise references establish a single-mode profile. Ten other white noise backgrounds (standard deviation .01) are reused across conditions. Seed 42 fixes backgrounds. Each injection begins at sample 12000 + 4300 times the zero-based background index. Levels describe injected RMS over its active interval relative to nominal background RMS. All use Hann envelopes. Clicks repeat four times at 250 ms spacing. Scoring greedily matches predictions and truth one-to-one at temporal IoU >= .5. Band IoU and onset and center-frequency errors apply only to matches. Bands are nominal tolerances, not measured signal support.

| Injection | Truth band Hz | Duration ms | Matches 0 / +10 dB | Truth per level | Target change dB 0 / +10 | SNR gain dB 0 / +10 |
|---|---|---:|---:|---:|---:|---:|
| 5 kHz tone | 4750-5250 | 800 | 10 / 10 | 10 | -.72 / -.50 | 6.03 / 6.45 |
| Linear sweep | 1200-4800 | 800 | 10 / 10 | 10 | -1.88 / -1.43 | 4.88 / 5.53 |
| Repeating noise clicks | 0-8000 | 20 | 0 / 0 | 40 | -5.41 / -3.97 | .51 / 2.35 |
| Decaying noise impact | 0-8000 | 25 | 0 / 0 | 10 | -5.26 / -3.60 | .67 / 2.79 |
| Broadband noise | 0-8000 | 800 | 0 / 10 | 10 | -3.20 / -1.74 | 2.56 / 4.19 |
| 10 Hz modulation of 2 kHz | 1800-2200 | 800 | 10 / 10 | 10 | -1.42 / -1.01 | 5.45 / 6.02 |

Across 120 mixtures, 70 of 99 predictions matched 180 events (70.7% precision, 38.9% recall, .242 unmatched predictions per clip). Zero clean alarms in 50 synthetic seconds cannot establish a useful field false alarm rate. At +10 dB there were 21 click and 8 impact predictions, but even a perfectly centered 64 ms minimum interval cannot reach .5 IoU for these signals. Matched sweep band IoU was only .087 and .109 because the event summarizes one peak. As in phase-2.1-localization.md, temporal coverage and frequency tracking require separate evaluation. Different backgrounds and matching rules prevent a direct historical performance comparison.

The mixture mask was held fixed and applied separately to known components. Their sum differed from preview by at most 1.63e-8. SNR gain subtracts full-recording background change from target change. All targets lost energy, including the clicks. No output clipping was measured. Mean preview cost ranged from 8.0 to 11.7 ms across conditions on this development host. This does not demonstrate audible improvement or diagnosis.

First execution exposed an out-of-range highest Mel bin. Both event frequencies and map coordinates now exclude the two filter edges. A 7.8 kHz regression and two other DSP tests passed before rerunning. Ruff flagged two unused tuple entries, corrected before the successful run.
