# PulseCheck local AI measurements | 2026-12-25

Ryzen 5 3600, Windows, 16,305 MiB usable RAM, GTX 1660 Super, 6,144 MiB VRAM.
Ollama served pulsecheck-ai (qwen3.5:4b) at context 8192 with thinking disabled,
seed 42, temperature 0.1 and a 2048-token output cap. Each run asked the same short
spectral peak question twice. Cold means unloaded from Ollama, with OS caches uncontrolled.

| Run | Output tokens | Decode tokens/s | Wall seconds | Available RAM MiB | Free VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| First baseline | - | - | - | 3888 | 4695 |
| First cold | 118 | 62.86 | 16.93 | 2912 | 771 |
| First warm | 118 | 64.51 | 1.91 | 2805 | 775 |
| Setup baseline | - | - | - | 4051 | 4700 |
| Setup cold | 122 | 64.57 | 13.38 | 2935 | 748 |
| Setup warm | 122 | 63.93 | 1.99 | 2846 | 744 |

Decode speed divides Ollama eval_count by eval_duration in seconds. Wall time
includes loading and prompt processing. The setup warm sample shows 5,400 MiB
VRAM in use system-wide and a 1,205 MiB drop in available RAM from baseline.
These are snapshots after each request. Peak use and process attribution were
not measured. Keep one inference worker given the limited spare VRAM.

| Six synthetic jobs per trial | One CPU worker | Three CPU workers |
| --- | ---: | ---: |
| First jobs/s | 3.10 | 8.22 |
| Setup jobs/s | 2.73 | 8.89 |

Each job estimates the peak of 64 noisy 10-second 16 kHz signals. All means were
440 Hz. Timings include executor startup and first-run NumPy import for the serial
trial. Ollama was unloaded. These short trials exclude queue overhead, concurrent
inference, actual dataset processing and training. No savings estimate.
[First measurements](local-ai-benchmark.jsonl) and [setup measurements](local-ai-setup-benchmark.jsonl).

## Operational limits

The supervisor samples available RAM and GPU 0 free memory before dispatch.
FFT admission needs 1792 MiB, inference 2560 MiB and 512 MiB VRAM, and training
3072 MiB RAM. Reserve another 256 MiB per active FFT job. These are initial
heuristics. Pending work waits for resources. Inference retries memory errors at
4096 then 2048 context before falling back to qwen3:4b. Keep prompts short to
avoid truncation. Models expire after two idle minutes.

Training runs alone. It stops resident Qwen models, verifies Ollama is empty
and requires 1536 MiB free VRAM. It halves the batch from 32 down to 1 on OOM.
Each attempt gets its own directory under .local-ai/runs with the trainer's
best.pt and reports when produced. Interrupted training restarts from the beginning.
The lock covers this queue and its benchmark only. No unattended overnight soak,
real GPU training, fresh held-out evaluation or fallback speed test was performed.
