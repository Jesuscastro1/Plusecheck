# Local assistant

Three participants contributed. Codex lead handled integration, raw input replay,
thresholds, application evaluation, review and Git. One Codex researcher implemented
and tested localization, pooling and reviewed the calibration logic. Local Qwen
served as the third assistant through Ollama. It proposed two opposite/same sign
gap tests which were reviewed, parametrized and run in Python. Its handoff
suggestion was to validate independent sessions. It had no shell privileges.
Deterministic scripts produced all metrics. No additional cloud agents ran.

Ollama loopback tags exposed pulsecheck-ai, qwen3.5:4b and qwen3:4b. Neither
lms nor llama-server was on PATH. Use python -m tools.local_ai to probe locally.
PULSECHECK_QWEN chooses an allowed installed model. The default pulsecheck-ai
uses Qwen 3.5 4B. Two calls succeeded on attempt zero. Bounded prompts,
8192 then 4096 context, 2048 output, 120 second timeout per attempt, JSON
proposal validation and metadata-only logging in .cache/v43/qwen.jsonl.
Keep the queue and GPU training stopped while using this separate adapter.
Never run generated commands or send raw recordings, secrets or private data.
