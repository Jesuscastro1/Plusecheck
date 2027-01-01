# Recording comparability

Compare one frozen normal query per unit with controlled versions of itself.
The raw branch keeps absolute band power, peak and level evidence. The shape
branch subtracts median band gain in bands within 50 dB of the reference peak.
The advisory path retains both differences and flags clipping, dropout, level
spread, gain and spectral mismatch. Never normalize the original recording away.

[Stress table](tables.md) covers all six gains, rumble, noise, low-pass response,
impulses, time offsets, duration, clipping, resampling and speed. Every +12 dB
case warned and median shape stayed near zero. Four of six noise and five of
six filtered examples warned. No 1% speed change warned. Shape alone misses
broad amplitude change. The C7 experiment likewise failed to improve all
machines. There are no independent device recordings or licensed speech trials.
These simulations measure descriptive responses, not diagnostic accuracy.

Separately, a first-bank application replay used five provisional references
and all 208 queries per unit. All passed quality. Its top-5% score macro AUC
was 0.78852. No production threshold is calibrated. Normal markers are
exploratory highlights, not fault alarms.
