# Synthetic manual evaluation v4-manual-001

Run .venv/Scripts/python -m tools.research.v4_manual_eval. The seven cases and five passages are invented software fixtures. No manufacturer source, hosted generation, or live neural search was used. Each case ran 100 times for timing only. See experiments/v4/manual_eval.json for the scored cases and example response.

Two supported questions retrieved all three expected passages. Recall@5 and mean reciprocal rank were 1.00. Precision@5 was 0.30 because five slots per question were counted, including unused slots. All three returned passages matched the exact model and the labeled source. All three quotations had matching citations. Unsupported claim rate was 0/3. The adapter abstained on all five unsupported, ambiguous or misleading queries. Local median lookup took 0.0155 ms and p95 took 0.0515 ms. External generation cost was zero.

Example for the synthetic FAN-2400 with a human-confirmed rattle: “Rattling may accompany a loose cover.” (Synthetic fan manual, page 2, Noise.) This example cannot establish a fault. Leave inspection to qualified staff.

These are regression checks with data designed around the adapter. Manufacturer verification, untrusted ingestion, mislabeled passages, paraphrases and independent evaluation remain open.
