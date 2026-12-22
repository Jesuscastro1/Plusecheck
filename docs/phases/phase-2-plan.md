# Exploratory protocol and plan, 19 December 2026

User authorized parallel research with Phase 1 still open. Preserve attempt 4 folds
and role rules. No id_06 for selection, no DCASE access. Compare on id_04 of both
types first (a known difficult development target). Test all 108 normals and 100
abnormals each. Hash-sort source normals independently per unit, use 32 train and
8 validation per source for the budget screen. Seed 42, four epochs Adam .001,
64 patches, keep lowest validation MSE. One CUDA worker, 20% memory, two CPU threads.
Freeze registry and source fingerprints before training. Local run name is variant,
type, target and seed under ml/artifacts/screen. Keep per-recording predictions.

Primary comparison uses legacy patch mean MSE and macro AUC across types. Matched
controls follow registry parent. Use stratified paired recording bootstrap, 95%
intervals conditional on units and seed. Secondary scores exploratory. Advance
only if both AUCs exceed .5 and macro beats matched control. Require all three
development folds and seeds 42/1337/2026 before any finalist decision. No
confirmatory scoring in this screen. Multiple comparisons preclude significance
claims. Evaluate injected events independently on held-out normal backgrounds,
with healthy source calibration, clean and nuisance controls. Keep enhancement
and playback separate from detection. Compare enrollment on identical test rows.
