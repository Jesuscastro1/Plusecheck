# Two-pass spectrum extraction

`pulsecheck_dsp.streaming.stream_log_mel` accepts a callable that replays
disjoint mono float32 chunks at the configured sample rate. Bound chunk size
to bound working memory. The first pass sums samples in float64 to compute
the recording-wide mean. The second subtracts this offset, applies fixed
gain and carries samples from the next unprocessed frame start into the
following block. The shared log-Mel transform handles each complete block.
Only recordings shorter than the FFT receive a zero-padded frame.

```python
from pulsecheck_dsp.streaming import stream_log_mel


def source():
    for start in range(0, len(waveform), 16384):
        yield waveform[start : start + 16384]


for mel_block in stream_log_mel(source):
    consume(mel_block)
```

Consume all output blocks in order. A downstream patcher must retain its
own overlap across blocks. The implementation detects length changes on
exhaustion and assumes identical content. Chunk boundaries may change.
A live microphone would require replayable storage for exact global DC
removal. Float64 reduction order and matrix block sizes can cause roundoff.

## CPU measurements

Run `uv run python tools/research/streaming_benchmark.py` and
`uv run python -m pytest -q packages/pulsecheck-dsp/tests/test_streaming.py`.
All 27 cases passed, including changing chunk sizes, single-sample chunks,
short signals, long signals, nondefault gain, invalid values and replay
length mismatch. Both benchmark durations and resolutions agreed with the
original pipeline to within 4.77e-7 absolute error.

| Seconds | Mel bins | Frames | Original ms | Two-pass ms | Original MiB | Two-pass MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 64 | 311 | 7.44 | 11.80 | 7.91 | 1.21 |
| 10 | 128 | 311 | 8.40 | 18.33 | 7.91 | 2.22 |
| 60 | 64 | 1874 | 48.79 | 49.57 | 47.63 | 1.22 |
| 60 | 128 | 1874 | 54.44 | 88.66 | 47.63 | 2.23 |

Median of seven warm single-thread runs on this VM using seeded synthetic
16 kHz audio with DC offset, 16,384 samples per chunk, FFT 1024 and hop 512.
Peak traced allocations were measured separately using tracemalloc, excluding
the input waveform, file I/O and retained downstream features. Native library
workspace can escape tracing. The two-pass version trades time for a smaller
working set, partly because the shared extractor rebuilds its filterbank on
every call. The existing full-recording path remains the default.
