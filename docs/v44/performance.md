# CPU performance and attention probes

[Probe output](../../experiments/v44/probes.json) uses the first normal query per unit and the original five-reference bank. Each number is a median of six per-unit medians of three calls. The 15-second input repeats the first five seconds after the ten-second recording. It is a timing fixture only.

Operation (ms) | 10 s | 15 s
---|---:|---:
Personal analysis including quality, maps and events | 13.36 | 18.62
Signed event extraction alone | 0.58 | 1.12
Enhanced playback generation | 21.44 | 46.36
128-sample transient channels and bursts | 21.62 | 32.51
Linear-band features and half-second summaries | 4.32 | 6.16

Timing excludes file decoding, browser, network, database and presentation. Do not sum the event and analysis rows. Peak probe process working set was 796463104 bytes including Torch and the data cache. This is not peak memory for training. GPU memory is inapplicable to these CPU runs. No mobile latency claim is supported. Maximum absolute reconstruction error for a zero enhancement mask was 5.61e-18 or less. This checks bypass reconstruction only.

The in-memory serialized state dictionaries used 10197 bytes for mean, 11529 for attention, 89816 for the 64-bin GroupNorm CNN and 125144 for the 128-bin version. These are architecture-size probes with initialized tensors. No weights are distributed. The 128-bin model had 29245 parameters and took 178 seconds for six fits. See [fits](../../experiments/v44/fits.json) for per-fold batched inference.

A seeded rerun of all six half-second attention fits reproduced the saved logits within tolerance. Added 5 or 100 ms bursts of Gaussian noise at four times recording SD at three fixed times per query. No injected example exceeded full scale. The strongest attention window overlapped the injection on 12/36 trials. Mean change in attention mass on overlapping windows was +.00136. Removing the highest-weight window on unmodified queries changed the average logit by -.0105 and substituting a healthy window by -.0086. These perturbations are correlated and cannot establish event precision. No event-level fusion is promoted.
