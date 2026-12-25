# V4.3 recovery point

Started on feature/pulsecheck-v4.2 at 7f4741c7ea8243dd79bf4e84a22459fcfd81d702,
matching its local origin tracking ref. Local recovery/v4.2-7f4741c and new
feature/pulsecheck-v4.3 started there. Windows, Ryzen 5 3600, 16 GB, GTX 1660
Super 6 GB, Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1, uv workspace. Prior
local AI queue and V4.2 serial audit changes were present and excluded from staging.
V4.2 comparison covers five, thirty and one hundred draws. Local gain, transfer
and recount outputs exist separately. No independent machine certification.

The development manifest covers 1,645 unique decoded ten-second audio clips.
Six units each supply 108 normal and 100 abnormal queries. The remaining 397
clips supply disjoint healthy enrollment pools. Recomputed envelope, Welch,
transient, state, clipping, level and kurtosis features from every waveform
and compared at absolute and relative tolerance 1e-5. The embedding file
passed the V4.2 SHA-256 check. We did not rerun the teacher or verify pretraining.
The diagonal component uses only the target's five healthy enrollment embeddings.

Rebuilt M12 and E_C_mean from these checked inputs. Every saved control macro
and unit field including confusion counts matched comparison.json within 1e-10
absolute error at each draw count. See [tables](tables.md) and [commands](experiment-log.md).
