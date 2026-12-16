# Dataset provenance and licensing

No datasets, audio samples or model weights have been downloaded or committed.
The code's MIT license does not apply to third-party data.

| Dataset | Planned use | Source / license status |
| --- | --- | --- |
| MIMII | Phase 1 fan and pump, one SNR first | [Official Zenodo record](https://zenodo.org/records/3384388); brief states CC BY-SA 4.0; verify metadata and terms before download |
| MIMII DUE | Optional Phase 2 domain evaluation | Brief states CC BY-NC-SA 4.0; non-commercial restriction must be verified and retained |
| ToyADMOS2 | Optional Phase 2 shift evaluation | No license verification yet; do not download until verified |
| Compressor / CNC data | Roadmap only | Not selected; provenance and license unknown |

MIMII citation: Harsh Purohit, Ryo Tanabe, Kenji Ichige, Takashi Endo, Yuki Nikaido,
Kaori Suefusa and Yohei Kawaguchi, *MIMII Dataset: Sound Dataset for Malfunctioning
Industrial Machine Investigation and Inspection*, 2019,
[arXiv:1909.09347](https://arxiv.org/abs/1909.09347),
[DOI:10.5281/zenodo.3384388](https://doi.org/10.5281/zenodo.3384388).

On 2026-12-16 search results exposed multi-GB archives and published MD5 checksums;
the full record could not be opened with the web reader. Therefore this scaffold
does not claim download-time license verification. Phase 1 must inspect official
metadata, select an explicit slice, print the license, verify published checksums,
and keep a manifest. The brief requests approval before downloads over roughly
5 GB; no such download has been attempted.

Do not automatically conclude that model weights are freely distributable just
because source audio is available. Record training sources and applicable terms
in each future model card and resolve uncertainty before shipping weights.
