# MIMII DUE benchmark C, descriptive development only

The verified fan archive produced source AUC .5002 and target AUC .5975
on 100 normal and 100 anomalous queries per domain. Both use the same
five healthy source references. Track B is blocked because there are fewer
than five healthy target training recordings per section.
The completed pump archive produced .6497 source and .6160 target AUC
with the same protocol and sample counts. The two comparisons cover 800
queries total. See [results](../../experiments/v41/domain_due.json).
The synthetic loader check used fabricated WAVs and an unreadable
section 01 sentinel to check the section boundary. It provides no evidence
about real detection quality.

Run `uv run python -m experiments.v41.domain_due` with local archives. The
script verifies archive size and publisher digest before decoding only
selected section 00 entries. It rejects exact decoded duplicates among
selected files per family and exact file overlap with the MIMII manifest.
M0 uses broadband envelope distance to the median. Track A takes five sorted
healthy source training recordings. Track B takes five sorted healthy target
training recordings when available. Both score the same labeled source and
target queries. There is no threshold fitting or candidate selection.

Section identifiers cannot prove machine or session independence. Shifted
audio, transformed copies and shared sessions remain possible. Neither
track supports a confirmation claim. Other sections and DCASE stay sealed.
