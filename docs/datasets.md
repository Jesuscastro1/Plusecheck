# Dataset provenance and licensing

No datasets, audio samples or model weights have been downloaded or committed.
The code's MIT license does not apply to third-party data.

| Dataset | Planned use | Source / license status |
| --- | --- | --- |
| MIMII | Phase 1 fan and pump at 6 dB | [Official Zenodo API](https://zenodo.org/api/records/3384388) returned `cc-by-sa-4.0`; downloader rechecks this before audio transfer |
| MIMII DUE | Optional Phase 2 domain evaluation | Brief states CC BY-NC-SA 4.0; non-commercial restriction must be verified and retained |
| ToyADMOS2 | Optional Phase 2 shift evaluation | No license verification yet; do not download until verified |
| Compressor / CNC data | Roadmap only | Not selected; provenance and license unknown |

MIMII citation: Harsh Purohit, Ryo Tanabe, Kenji Ichige, Takashi Endo, Yuki Nikaido,
Kaori Suefusa and Yohei Kawaguchi, *MIMII Dataset: Sound Dataset for Malfunctioning
Industrial Machine Investigation and Inspection*, 2019,
[arXiv:1909.09347](https://arxiv.org/abs/1909.09347),
[DOI:10.5281/zenodo.3384388](https://doi.org/10.5281/zenodo.3384388).

On 2026-12-16 the web reader could not open the full record; a subsequent official
API request succeeded and returned the license, file sizes and MD5 checksums.
The [Phase 1 plan](phases/phase-1-plan.md) records the exact fan/pump archive metadata.
Total compressed size is 17,817,750,669 bytes. The brief requests approval before
downloads over roughly 5 GB; approval remains pending and no audio transfer has
been attempted. The downloader defaults to metadata inspection, prints the
license, checks sizes/checksums and saves provenance with downloaded data.

Do not automatically conclude that model weights are freely distributable just
because source audio is available. Record training sources and applicable terms
in each future model card and resolve uncertainty before shipping weights.
