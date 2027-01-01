# Fan 00 development investigation

Historical E_C_mean bank recall ranged from zero to 86%. The new distance control has a different scale and decision rule. Across 100 five-reference banks its recall ranged from .40 to .71, with false alarms .3684. Fifteen examples narrowed the range to .54-.71 but raised overall macro false alarms. Selecting five medoids from fifteen produced .54-.84 on this fan and .3792 false alarms. Better recall here is costly. In the medoid study fan 04 had the lowest recall at .2105.

For fan 00, Spearman correlations of five-bank recall with mean reference level, level spread and spectral state spread were -.073, -.096 and .264. The latter is descriptive. Banks overlap and can share atypical examples.

Group | Count | Mean level dB | Median peak envelope bin
---|---:|---:|---:
Detected in under 20% of banks |17|-46.39|12
Detected in over 80% |26|-42.64|11
Top decile healthy by mean score |11|-46.15|1

The envelope grid spacing is 16000/4096 Hz. The nearby fault-group peaks do not identify shaft speed. The low level of frequently missed recordings resembles the high-scoring healthy group. Top-k and mean MIL both missed every abnormal fan 00 query at their transferred cutoffs. These observations cannot identify a physical cause. Independent speed, position and session metadata, embedding clusters and labeled attention events remain missing. No fan-specific rule was introduced.
