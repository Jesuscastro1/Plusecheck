# Audit dispositions

| Finding | Disposition | Evidence and response |
|---|---|---|
| Opposite directions recur | Confirmed bug | A loss followed by a gain after a gap returned true. Signed matching rejects it. |
| Global growth labels a steady event increasing | Confirmed bug | Four unchanged events with rising global scores reproduced it. Compare matched event dB. Legacy summaries lacking magnitude retain descriptive fallback. |
| First clip selects numerical reference and audio | Confirmed order dependence | First entry and bank 1 were hardcoded. All 120 permutations now select the same clip and level. |
| Concurrent bands collapse | Confirmed limitation | Legacy time grouping yields one box on the regression map. Signed components preserve separated bands. |
| One bin triggers a marker | Intentional sensitivity with a noise cost | Retain legacy control. New support rules lose real short-event sensitivity in simulation. |
| Low MAD inflates evidence | Statistical weakness | Retain 2 dB regularization. Quiet and gain stress remain problematic. |
| Provisional implies healthy | Unable to reproduce automatic verification | A persistent 800 Hz tone can enter every reference. Repeated increasing scans left center and provisional state unchanged. No acoustic-only health certification. |
| Reference or query overlap | Not observed on these inputs | Path, bank, label and decoded hash checks. Missing session provenance still limits conclusions. |

The PCM tests use opposite stereo channels at 16, 44.1 and 48 kHz. The service
intentionally selects channel one, resamples and preserves a 440 Hz sine's RMS.
A silent first channel can therefore hide channel two. Reject nonfinite and
out-of-range input. See [localization](localization.md) for frame and edge limits.
A recording that differs in gain or mode cannot establish a mechanical fault.
