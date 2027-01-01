# Local Qwen task queue

The existing tools.local_ai adapter called localhost only. Ollama listed pulsecheck-ai, qwen3.5:4b and qwen3:4b. The adapter log recorded pulsecheck-ai. No source files, audio, shell access or numerical results were sent. CPU studies kept the GPU free.

ID | Input files | Operation and expected output | Status and validation | Retries
---|---|---|---|---:
Q1 | none | connectivity assertion | Transport passed. Rejected triple equals as Python. | 0
Q2 | none, tensor contract only | pytest padding test | Rejected wrong fixture, rank-three mask and comparison with empty bags. Replaced with valid-prefix equivalence tests. | 0
Q3 | none, development design only | two-sentence handoff caveat | Accepted after editing. Verified six units and repeated banks against manifest. Initial 120 s timeout recovered via adapter retry. | 1

No generated patch ran automatically. Performance and metric summaries were computed directly in Python.
