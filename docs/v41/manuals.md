# V41-E033 • Manufacturer evidence

The evaluation uses manual paraphrases of manufacturer troubleshooting and startup passages. No raw PDF, private audio or customer data was transmitted or bundled. Three exact model controls use public Grundfos instructions. Seven family documents remain excluded from customer explanations. The public search index supplied page excerpts when direct PDF opening failed. Titles and section labels are descriptive. Editions and publication dates remain unknown. The recorded lookup timestamp identifies the collection session. No family result implies SKU compatibility.

- [ALPHA 15-55 HWR-T, page 12](https://www.grundfos.com/content/dam/local/en-us/activity-assets/domestic-cold-water/downloads/Grundfosliterature-6512334-ALPHA%2015-55%20HWR-T-IO.pdf#page=12)
- [ALPHA 15-55 HWR-D, page 19](https://www.grundfos.com/content/dam/local/en-us/activity-assets/domestic-cold-water/downloads/Grundfosliterature-6128280-ALPHA-15-55-HWR-D-IO.pdf#page=19)
- [ALPHA2 26-99, page 8](https://www.grundfos.com/content/dam/local/en-us/activity-assets/domestic-cold-water/downloads/99475108_1220_ALPHA%2026-99_IO.pdf#page=8)
- [ALPHA2 family, page 19](https://api.grundfos.com/literature/Grundfosliterature-5235366.pdf#page=19)
- [ALPHA1 family, page 15](https://api.grundfos.com/literature/Grundfosliterature-5261414.pdf#page=15)
- [UPM4 family, page 17](https://api.grundfos.com/literature/Grundfosliterature-6890134.pdf#page=17)
- [UPM3 family, page 20](https://api.grundfos.com/literature/Grundfosliterature-6821080.pdf#page=20)
- [ALPHA2 family US, page 16](https://api.grundfos.com/literature/Grundfosliterature-6013343.pdf#page=16)
- [UP Series 200, page 8](https://api.grundfos.com/literature/Grundfosliterature-4362862.pdf#page=8)
- [ALPHA1 L family, page 10](https://api.grundfos.com/literature/Grundfosliterature-5992814.pdf#page=10)

The two HWR manuals list trapped air or absent liquid among possibilities for pump noise. The 26-99 instructions mention air during startup. No diagnosis or repair follows from these summaries. The offline script reuses the passage text slot for paraphrases only. Do not use the test collection as a live quotation catalog. No signed reviewer approval or redistribution license is implied.

## Evaluation

Run uv run python -m tools.research.v41_manuals. The source list, expected document indices and scored cases are in experiments/v41/manuals.json. Three positive prompts each retrieved their single expected document. Recall@5 and reciprocal rank were 1.0. Precision@5 was 0.20 counting all five slots. All three returned summaries matched the expected model and citation, with complete citation coverage and zero unsupported summaries under these hand-authored labels. All 13 unsupported cases abstained, including similar model numbers and unsupported sound descriptions. Median local lookup took 0.0453 ms across 100 repetitions per case with no generation charges. Three positive cases and one eligible candidate each cannot establish ranking quality or generalization.

The V4 title-prefixed chunks and model guard now use BM25 with optional reciprocal rank fusion. With Chroma and sentence-transformers unavailable locally, live MPNet, Chroma and Groq remain untested. The separate structured report accepts observation metadata, blocks poor-quality requests and leaves customer actions empty. It has no live browser integration. Confirm document revisions, human review and permission before publishing. Test retrieval against competing passages within one exact model before interpreting ranking metrics.
