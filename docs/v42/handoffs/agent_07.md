# Agent 07 | DSP feature families and fan 00

Status: scores complete, common evaluation run. Negative result. No promotion.

## Method
experiments/v42/dsp.py extracts four families from the raw MIMII WAVs (channel 0, 10 s,
16 kHz) for all six units, with no per-unit switching:

- hires: Welch log power, 4096-point segments (3.9 Hz bins)
- tonal: hires minus a 31-bin running median (narrowband peaks)
- mel: 128-band log mel energies
- mod: 0-62 Hz amplitude-modulation spectra of 16 log-spaced band envelopes

Scoring uses the five references only: per-bin |q - median| / max(1 dB, 1.4826 MAD),
pooled by mean and top-10% bins, raw and with Agent 02 max-reference normalization.
Features cached at .cache/v42/dsp_features.npz (local, not committed). Extraction 26 s on
12 CPUs for 1,645 clips.

Ensemble D was fixed before any dsp score was evaluated: set C plus F_hires_mean_max and
F_mod_mean_max.

## Results (5 draws; fan 00 shown because it is the binding unit)

| Method | Macro AUC | Worst AUC | FPR | Misses | Fan 00 AUC |
|---|---:|---:|---:|---:|---:|
| M12 control | .9046 | .7339 | .0549 | .4793 | .734 |
| E_C_mean (Agent 11) | .9426 | .7995 | .0556 | .3597 | .800 |
| E_D_mean | .9311 | .7629 | .0556 | .4053 | .763 |
| E_D_max | .9269 | .7639 | .0583 | .3440 | .764 |
| F_mel_mean | .9086 | .7187 | .0531 | .4723 | .719 |
| F_mod_mean | .7334 | .6400 | .0528 | .7077 | .671 |
| F_tonal_mean | .7342 | .5438 | .1417 | .8227 | .645 |

100-draw results agree (experiments/v42/comparison.json). No family raises fan 00 above
the existing envelope/BEATs components. Adding hires and mod to the ensemble dilutes it.
Modulation and tonal features are weak on every unit, so the fan 00 faults in this split do
not show up as rotation-rate modulation or new narrowband tones at these resolutions.

## Interpretation
Fan 00 appears capped near .80 AUC for hand-built spectral features with five references.
Agent 01 found only 1 of 313 fan 00 M12 misses was threshold-compatible; the rest score
inside the healthy range. Remaining options: learned representations (Agent 08), gain or
domain normalization (Agent 05), or more or better-matched healthy references, which the
five-reference requirement forbids.

## Reproduce
uv run python -m experiments.v42.dsp
uv run python -m experiments.v42.calibration
uv run python -m experiments.v42.ensemble
uv run python -m experiments.v42.compare
uv run python -m pytest -q ml/tests/test_v42_dsp.py
