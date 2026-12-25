# Ranking versus transferred thresholds

Every outer fold excludes the target unit's queries from score normalization
and threshold selection. Take the next representable value above the selected
healthy order statistic and alert on equality or above. Discrete ties can make
the rate conservative. E_C_mean combines bank-relative envelope and M12 scores
with a shrinkage diagonal embedding distance. C0 pools five source units at 5%.
The missing link is transfer. C0's macro oracle recall at 5% is 77.64%, versus
63.87% from the source cutoff. Even oracle recall falls short of 80%.

| Development screen | Five-draw false alarm | Miss | Decision |
|---|---:|---:|---|
| C0 global | 5.56% | 35.97% | historical control |
| C1 family | 6.27% | 33.80% | keep as diagnostic |
| C2 split on >1 dB bank-level mismatch | 5.96% | 37.23% | reject |
| C3 ratio to leave-one-out median | 5.71% | 38.67% | reject |
| C4 midpoint of family and global 4% cutoffs | 5.06% | 38.23% | predeclared conservative test |
| C5 median of source-unit empirical cutoffs | 7.28% | 29.33% | reject |
| C7 C4 plus centered Welch distance | 4.69% | 36.77% | test combined |

C4 is partial pooling across families on top of personal bank evidence. The
score arrays subtract the difference between the chosen and global cutoffs
on the target diagonal. Thus threshold refers to shifted scores. C4 and C7
also save unshifted_cutoff. Only C2 varies the shift by recording. C6 was
ineligible. Five independent conformal examples give minimum p = 1/6, and
overlapping leave-one-out banks are not independent calibration sessions.
No valid personal 5% guarantee follows.

At 30 draws C4/C7 false alarms were 4.34/4.64% with 39.56/39.04% misses.
At 100 draws C4 reduced false alarms on all six units but increased misses
on every unit, most strongly on fan 04 (+9.12 points). C7 improved pump 04
recall by 19.75 points relative to C0 but lost 24.70 on fan 04. It doubles
neither evidence nor sample size to add correlated spectral features.
Reject both as replacements. [Numerical results](tables.md) and
[diagnostics](diagnostics.png).
