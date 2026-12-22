# Paired cosine hybrid replay

Run python tools/research/v4_hybrid.py with the local archived enrollment predictions and ml/data/interim/beats_iter3_plus_as2m.npz. Git hash in experiments/v4/hybrid.json identifies the pre-V4 checkpoint. The new script also imports metrics from v4_models.py. No training, downloads or untouched confirmation data were used.

The original A-scores.csv was absent. Reconstruct nearest-reference cosine distance from cached 768-dimensional frozen embeddings for fan and pump 04 only. Verify the historical Attempt 4 manifest hash, five distinct normal reference paths per ordered draw disjoint from queries, and identical 108 normal and 100 abnormal query paths and labels per machine. The replay reproduces historical BEATs, spectral and spatial per-draw ROC areas within 1.2e-16. This validates ranking metrics rather than exact equality of individual floating-point predictions.

Use nearest-reference cosine distances throughout, on a fixed mathematical scale of 0 to 2. Average each pair with equal weights and each triple with one-third weights before computing metrics. No test normalization, tuned weights or query threshold. The numeric range is shared but empirical distributions can differ. Spectral means use the source-standardized log-Mel profiles. CNN features are spatial autoencoder latents. BEATs scores are identical across the architecture columns. Average five draw metrics within each machine, then weight both machines equally.

| Inputs | V2 ROC | V3.1 ROC | V3.1 fan | V3.1 pump | V3.1 sensitivity at <=5% false positives |
|---|---:|---:|---:|---:|---:|
| Spectral | .9390 | .9462 | .8976 | .9948 | .761 |
| CNN | .9384 | .9356 | .9175 | .9536 | .764 |
| BEATs | .9244 | .9244 | .8773 | .9714 | .636 |
| Spectral + CNN | .9427 | .9502 | .9119 | .9885 | .749 |
| Spectral + BEATs | .9424 | .9465 | .9004 | .9926 | .733 |
| CNN + BEATs | .9397 | .9398 | .9099 | .9698 | .727 |
| All | .9443 | .9496 | .9108 | .9885 | .732 |

The V3.1 spectral and CNN pair gains .0040 ROC over spectral cosine but loses .012 sensitivity at the empirical 5% operating point. Its ROC trails the separately replayed spectral median (.9635) on these same 416 recordings. Keep the statistical control. These inspected units do not support product claims, estimates of field false alarms or model selection for independent validation. Only one seed was available. Session independence, licensing for deployment, model cost and real-device usability remain separate questions.
