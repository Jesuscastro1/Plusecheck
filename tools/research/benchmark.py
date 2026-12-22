"""Single CPU worker, run each variant in a clean process."""

import argparse
import json
import os
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.enhancement import enhance
from pulsecheck_dsp.io import load_wav
from pulsecheck_dsp.melspec import log_mel
from pulsecheck_dsp.normalize import normalize
from pulsecheck_dsp.windows import patches
from pulsecheck_ml.localization import anomaly_heatmap, events, extract_residual_map, fit_reference
from pulsecheck_ml.models.spatial import SpatialAE


@torch.inference_mode()
def benchmark(name):
    torch.set_num_threads(1)
    folder = Path("ml/artifacts/screen") / f"{name}_fan_id_04_42"
    run = json.loads((folder / "run.json").read_text())
    cfg = FeatureConfig(**run["features"])
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model = SpatialAE(**run["arch"]).eval()
    model.load_state_dict(state["weights"])
    mu, sd = state["mu"].numpy(), state["sd"].numpy()

    def read(i):
        wav, sr = load_wav(Path("ml/data/raw/mimii") / run["train"][i])
        assert sr == cfg.sr
        return wav

    def prepare(wav):
        mel = (log_mel(normalize(wav, cfg.gain_db), cfg) - mu) / sd
        x, starts = patches(mel)
        return torch.from_numpy(x)[:, None], starts, mel.shape[1]

    def residual(x, y, starts, frames):
        return extract_residual_map(x[:, 0].numpy(), y[:, 0].numpy(), starts, frames)[0]

    bank = []
    for i in range(1, 6):
        x, starts, frames = prepare(read(i))
        bank.append(residual(x, model(x), starts, frames))
    ref = fit_reference(bank)
    wav = read(0)
    times = []
    for _ in range(25):
        t = time.perf_counter
        a = t()
        x, starts, frames = prepare(wav)
        b = t()
        y = model(x)
        c = t()
        heat = anomaly_heatmap(residual(x, y, starts, frames), ref)
        events(heat, cfg, len(wav) / cfg.sr)
        d = t()
        enhance(wav, heat, cfg)
        e = t()
        model(x[:1])
        f = t()
        times.append([b - a, c - b, d - c, e - d, e - a, f - e])
    print(name, torch.__version__, model.profile(cfg.n_mels))
    print("prepare forward localize enhance total patch (ms, median/p95)")
    print(np.percentile(np.asarray(times[5:]) * 1000, [50, 95], axis=0))
    if os.name == "nt":
        import ctypes

        counters = (ctypes.c_size_t * 10)()
        size = ctypes.sizeof(counters)
        counters[0] = size
        if ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(counters), size
        ):
            print("Peak working set MiB", counters[1] / 2**20)
    exported = torch.export.export(model, (x,)).module()
    prediction = exported(x)
    torch.testing.assert_close(prediction, y)
    print("export max abs", float((prediction - y).abs().max()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["V2", "V3.1"])
    benchmark(parser.parse_args().name)
