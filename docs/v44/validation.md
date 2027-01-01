# Validation scope

The six previously inspected units supplied 1248 ten-second queries and 397 distinct enrollment sources. The manifest replay verified 1645 unique decoded fingerprints and ordered path/sample hashes. No protected DCASE or reserved MIMII DUE material was used. Session linkage, near duplicates and unseen-machine performance cannot be certified from those hashes.

Independent calculation counted positive/negative pairs, half-credit ties and threshold exceedances on each of six units for mean and top-k. All twelve AUC and recall pairs matched to six decimals. The comparison generator also cross-checks all MIL AUCs against sklearn and transferred recall against score arrays. The independent calculation is a numerical check, not a second dataset.

The synthetic event suite passed 14 tests. The targeted MIL and backend run passed 21 tests with a pytest cache permission warning. The initial full check passed Python lint and formatting, strict configured mypy, frontend lint and type checks, 333 Python tests and one Vitest test. One existing ONNX test skipped because ONNX was absent. These workspace counts include local tests that predate the branch. Browser JavaScript also passed node --check.

A local headless Chrome fixture used a synthetic report with a reduced band. It verified that the 4x chart width, independent reference duration, context button and five linked plots appeared. The first asynchronous snapshot preceded audio decoding. The passing fixture stubbed decoding and retrieval, so it does not establish physical playback, microphone capture or network behavior. No real equipment, mobile browser, remote CI or HTTPS test is claimed.

See [comparison tables](tables.md), [plots](diagnostics.png), [component probes](connected-components.md) and [transient probes](transient-detection.md). No classification promotion and no gate change.
The final full rerun also passed after formatting. The study covers 13 configurations and 78 fitted development folds. See [attention injection and timing](performance.md) for a second replay of six attention folds.
