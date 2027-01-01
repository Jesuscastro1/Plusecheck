# Local AI infrastructure plan

1. Reuse the V4.1 role list and one Ollama alias, with a smaller fallback download.
2. Gate CPU experiments on memory and serialize inference and GPU training.
3. Persist local outputs and recover interrupted work without executing generated code.
4. Measure generation and synthetic CPU throughput. Validate restart, lock and OOM
   paths plus workspace checks. Leave the Phase 1 decision unchanged.
