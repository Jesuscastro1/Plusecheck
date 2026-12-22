"""Compare identity, abnormality and additive-noise separation in one fixed space."""

import json

import numpy as np
import torch
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.io import load_wav
from pulsecheck_dsp.melspec import log_mel
from pulsecheck_dsp.normalize import normalize
from pulsecheck_dsp.windows import patches
from pulsecheck_ml.models.spatial import SpatialAE
from report import write
from screen import OUT, ROOT, digest, roles
from sklearn.metrics import silhouette_score


@torch.inference_mode()
def probe(machine, key):
    path = OUT / f"{key}_{machine}_id_04_42"
    run = json.loads((path / "run.json").read_text())
    cfg = FeatureConfig(**run["features"])
    state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    model = SpatialAE(**run["arch"]).eval()
    model.load_state_dict(state["weights"])
    vectors = []
    for unit in ("id_00", "id_02", "id_04"):
        test = roles(machine, unit)[2]
        for label in (0, 1):
            for p in sorted(
                (p for p, v in test.items() if v == label), key=lambda p: digest(p.encode())
            )[:32]:
                if p in run["train"] or p in run["val"]:
                    raise ValueError("Invalid probe")
                x = normalize(load_wav(ROOT / p)[0])
                rng = np.random.default_rng(int(digest(p.encode())[:16], 16) ^ 42)
                noise = rng.standard_normal(len(x)).astype("f")
                noise -= noise.mean()
                noise *= x.std() / (noise.std() * 10**0.5)
                for sample in (x, x + noise):
                    m = (log_mel(sample, cfg) - state["mu"].numpy()) / state["sd"].numpy()
                    z = model.encode(torch.from_numpy(patches(m)[0])[:, None])
                    vectors.append(z.mean((0, 3)).flatten().numpy())
    a = np.stack(vectors).reshape(3, 2, 32, 2, -1)

    def sil(b):
        labels = np.repeat(np.arange(len(b)), b.size // (len(b) * b.shape[-1]))
        return silhouette_score(b.reshape(-1, b.shape[-1]), labels)

    return dict(
        machine=machine,
        model=key,
        identity_normal=sil(a[:, 0, :, 0]),
        identity_balanced=sil(a[:, :, :, 0]),
        fault_balanced=sil(a[:, :, :, 0].swapaxes(0, 1)),
        noise_balanced=sil(np.moveaxis(a, 3, 0)),
        **{f"fault_id_0{2 * i}": sil(a[i, :, :, 0]) for i in range(3)},
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    write("audit-latent.csv", [probe(m, k) for m in ("fan", "pump") for k in ("V2", "V3.1")])
