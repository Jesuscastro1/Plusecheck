"""Verify saved playback assets and plot fixed, level-matched spectral examples."""

from pathlib import Path

import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("ml/artifacts/playback")
errors = []
peaks = []
for machine in ("fan", "pump"):
    for folder in sorted(root.glob(f"{machine}-*")):
        clean, target, mixed = [
            sf.read(folder / f"{key}.wav")[0] for key in ("clean", "injection", "combined")
        ]
        np.testing.assert_allclose(clean + target, mixed, atol=1e-6)
        levels = []
        for path in folder.glob("matched-*.wav"):
            y, sr = sf.read(path)
            assert sr == 16000 and len(y) == 160000
            levels.append(np.linalg.norm(y))
            peaks.append(np.abs(y).max())
        assert len(levels) == 7
        errors.append(20 * np.log10(max(levels) / min(levels)))
    folder = root / f"{machine}-1-tone"
    fig, axes = plt.subplots(4, 2, figsize=(11, 8), sharex=True, sharey=True, layout="constrained")
    for j, model in enumerate(["V2", "V3.1"]):
        for i, method in enumerate(["original", "mask", "band", "subtract"]):
            name = "original" if i == 0 else f"enhanced-{model}-{method}"
            audio, sr = sf.read(folder / f"matched-{name}.wav")
            ax = axes[i, j]
            _, _, _, im = ax.specgram(
                audio, NFFT=1024, Fs=sr, noverlap=512, cmap="magma", vmin=-110, vmax=-40
            )
            ax.set_title(f"{model} · {method}")
    fig.colorbar(im, ax=axes, label="Power density (dB/Hz)")
    fig.supxlabel("Time (s)")
    fig.supylabel("Frequency (Hz)")
    fig.savefig(root / f"{machine}-tone.png", dpi=135)
    plt.close(fig)
assert len(errors) == 60 and max(errors) < 0.01 and max(peaks) < 1
print(len(errors), max(errors), max(peaks))
