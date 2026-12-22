"""Paired source-free stress tests on the inspected id_04 development fold."""

import csv

import numpy as np
import torch
from listen import Detector
from pulsecheck_dsp.io import load_wav
from pulsecheck_dsp.melspec import log_mel
from pulsecheck_dsp.normalize import normalize
from pulsecheck_dsp.windows import patches
from screen import OUT, ROOT, digest, roles
from sklearn.metrics import roc_auc_score


@torch.inference_mode()
def run(machine, variant):
    model = Detector(variant, machine)
    _, _, tests = roles(machine, "id_04")
    with (OUT / f"{variant}_{machine}_id_04_42" / "scores.csv").open() as f:
        original = {r["path"]: float(r["mean"]) for r in csv.DictReader(f)}
    scores, zeros = [], []
    for path in tests:
        audio = normalize(load_wav(ROOT / path)[0])
        rng = np.random.default_rng(int(digest(path.encode())[:16], 16) ^ 42)
        noise = rng.standard_normal(audio.size).astype("f")
        noise -= noise.mean()
        noise *= audio.std() / (noise.std() * 10**0.5)
        samples = [audio, audio * 10**0.3, audio + noise]
        batch = np.concatenate(
            [patches((log_mel(x, model.cfg) - model.mu) / model.sd)[0] for x in samples]
        )
        b = torch.from_numpy(batch)[:, None]
        z = model.net.encode(b)
        e = (model.net.decode(z) - b).square().reshape(3, -1).mean(1).numpy()
        np.testing.assert_allclose(e[0], original[path], rtol=2e-5)
        scores.append(e)
        zeros.append(
            (z == 0).reshape(3, -1, z.size(1), z.size(2), z.size(3)).sum((1, 3, 4)).numpy()
        )
    counts = np.sum(zeros, axis=0)
    sites = len(tests) * z.size(0) // 3 * z.size(2) * z.size(3)
    y = list(tests.values())
    for idx, s in enumerate(np.array(scores).T):
        print(
            machine,
            variant,
            idx,
            round(roc_auc_score(y, s), 5),
            np.flatnonzero(counts[idx] == sites),
            (100 * counts[idx] / sites).round(3),
            flush=True,
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for machine in ("fan", "pump"):
        for variant in ("V2", "V3.1"):
            run(machine, variant)
