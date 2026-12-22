"""Create local, level-matched listening sets and a paired injection benchmark."""

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import matplotlib.image as image
import numpy as np
import soundfile as sf
import torch
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.enhancement import enhance, segment
from pulsecheck_dsp.io import load_wav
from pulsecheck_dsp.melspec import log_mel
from pulsecheck_dsp.normalize import normalize
from pulsecheck_dsp.windows import patches
from pulsecheck_ml import localization as loc
from pulsecheck_ml.models.conv_ae import ConvAutoencoder
from pulsecheck_ml.models.spatial import SpatialAE
from screen import OUT, ROOT, digest, roles

HISTORY = {
    "fan": "20261217T044835071351Z_fan_fecf743ae97580a0",
    "pump": "20261217T050123987856Z_pump_fecf743ae97580a0",
}


class Detector:
    def __init__(self, name, machine, root=OUT):
        self.name = name
        if name == "Historical V2":
            folder = Path("ml/artifacts/runs") / HISTORY[machine]
            run = json.loads((folder / "results.json").read_text())
            manifest = Path("ml/data/manifests/splits-phase1.csv")
            if digest(manifest.read_bytes()) != run["manifest_sha256"]:
                raise ValueError("Historical manifest mismatch")
            with manifest.open() as f:
                val = [
                    r["path"]
                    for r in csv.DictReader(f)
                    if r["machine_type"] == machine
                    and r["split"] == "validation"
                    and r["label"] == "normal"
                ][:16]
            self.net = ConvAutoencoder([32, 64, 8])
            self.net.load_state_dict(
                torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
            )
            self.cfg = FeatureConfig(**run["feature_config"])
            self.mu, self.sd = [
                np.array(run["normalization"][k], dtype="f")[:, None] for k in ("mean", "std")
            ]
        else:
            folder = root / f"{name}_{machine}_id_04_42"
            if not (folder / "result.json").is_file():
                raise ValueError(f"Training incomplete in {folder}")
            run = json.loads((folder / "run.json").read_text())
            val = run["val"]
            self.cfg = FeatureConfig(**run["features"])
            ck = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
            self.net = SpatialAE(**run["arch"])
            self.net.load_state_dict(ck["weights"])
            self.mu, self.sd = ck["mu"].numpy(), ck["sd"].numpy()
        self.net.eval()
        maps = [self.maps(load_wav(ROOT / p)[0])[0] for p in val]
        self.ref = loc.fit_reference(maps)
        self.threshold = float(
            np.quantile([loc.anomaly_heatmap(r, self.ref).max() for r in maps], 0.95)
        )

    @torch.inference_mode()
    def maps(self, a):
        x = log_mel(normalize(a), self.cfg)
        b, starts = patches((x - self.mu) / self.sd)
        y = self.net(torch.from_numpy(b)[:, None]).numpy()[:, 0]
        n = x.shape[1]
        residual, _ = loc.extract_residual_map(b, y, starts, n)
        return residual, x, loc.merge_patches(y, starts, n) * self.sd + self.mu


def export(site, prefix, x, y, h, events, score, detector, urls):
    def png(key, data, lo, hi):
        path = prefix + key + ".png"
        image.imsave(site / path, data, origin="lower", cmap="magma", vmin=lo, vmax=hi)
        return path

    return dict(
        name=detector.name,
        score=score,
        audio=urls,
        events=events,
        spectrogram=png("mel", x, -23, 4),
        reconstruction=png("rec", y, -23, 4),
        heatmap=png("z", h, 0, 12),
        frequency=h.max(1).tolist(),
        timeline=h.max(0).tolist(),
    )


def main(full=False):
    torch.set_num_threads(1)
    root = Path("ml/artifacts/full-source") if full else OUT
    site = root / "listening"
    site.mkdir(exist_ok=True)
    rows = []
    samples = []
    for m in HISTORY:
        keys = ("V2", "V3.1") if full else ("Historical V2", "V2", "V3.1")
        nets = [Detector(k, m, root) for k in keys]
        tests = roles(m, "id_04")[2]
        for j in range(3):
            for kind in ["clean", "real", *loc.KINDS]:
                path = [p for p, v in tests.items() if v == int(kind == "real")][j]
                clean, sr = load_wav(ROOT / path)
                a, truth = (
                    loc.inject(clean, sr, kind, 42 + j, 10 * j)
                    if kind in loc.KINDS
                    else (clean, None)
                )
                if kind == "nuisance":
                    truth = None
                save = j == 1
                prefix = f"{m}-{kind}"
                models = []
                tracks = {prefix + ".wav": a}
                for i, d in enumerate(nets):
                    start = time.perf_counter()
                    res, x, y = d.maps(a)
                    t = time.perf_counter()
                    h = loc.anomaly_heatmap(res, d.ref)
                    ev = loc.events(h, d.cfg, 10, threshold=d.threshold)
                    u = time.perf_counter()
                    enhanced = enhance(a, h, d.cfg)
                    end = time.perf_counter()
                    row = dict(
                        machine=m,
                        model=d.name,
                        path=path,
                        kind=kind,
                        draw=j,
                        score=float(res.mean()),
                        maps_ms=(t - start) * 1000,
                        local_ms=(u - t) * 1000,
                        enhance_ms=(end - u) * 1000,
                        count=len(ev),
                        threshold=d.threshold,
                    )
                    if kind != "real":
                        row.update(loc.event_metrics(ev, truth, 10))
                        fixed = loc.event_metrics(loc.events(h, d.cfg, 10), truth, 10)
                        row.update({"fixed_" + k: v for k, v in fixed.items()})
                    if truth:
                        target = a - clean
                        for strength in (0.3, 0.65, 0.9):
                            bg = enhance(clean, h, d.cfg, strength)
                            signal = enhance(target, h, d.cfg, strength)
                            ratio = np.linalg.norm(signal) / np.linalg.norm(target)
                            row[f"gain_{strength}"] = 20 * np.log10(
                                ratio * np.linalg.norm(clean) / np.linalg.norm(bg)
                            )
                            row[f"target_db_{strength}"] = 20 * np.log10(ratio)
                            projected = target * (np.dot(target, signal) / np.dot(target, target))
                            row[f"si_sdr_{strength}"] = 20 * np.log10(
                                np.linalg.norm(projected)
                                / max(1e-12, np.linalg.norm(signal - projected))
                            )
                        row["gain_db"] = row["gain_0.65"]
                        row.update(truth)
                        lo = int(truth["start_seconds"] * sr / d.cfg.hop)
                        hi = int(truth["end_seconds"] * sr / d.cfg.hop) + 1
                        row["time_mass"] = float(h[:, lo:hi].sum() / max(h.sum(), 1e-9))
                    rows.append(row)
                    if save:
                        key = f"{prefix}-{i}"
                        urls = [key + str(k) + ".wav" for k in range(3)]
                        tracks.update(
                            zip(
                                urls,
                                [enhance(a, h, d.cfg, 0.3), enhanced, enhance(a, h, d.cfg, 0.9)],
                                strict=True,
                            )
                        )
                        models.append(export(site, key, x, y, h, ev, row["score"], d, urls))
                        if ev:
                            for label, wave in [("original", a), ("enhanced", enhanced)]:
                                sf.write(
                                    site / (key + label + ".wav"),
                                    segment(wave, ev[0]["start_seconds"], ev[0]["end_seconds"]),
                                    sr,
                                )
                if save:
                    level = {k: v / np.sqrt(np.mean(v**2)) for k, v in tracks.items()}
                    scale = 0.95 / max(np.max(np.abs(v)) for v in level.values())
                    for k, v in level.items():
                        sf.write(site / k, v * scale, sr)
                    samples.append(
                        dict(
                            name=("Full source " if full else "") + prefix,
                            original=prefix + ".wav",
                            models=models,
                            truth=truth,
                            waveform=np.stack(
                                [a.reshape(-1, 80).min(1), a.reshape(-1, 80).max(1)], axis=1
                            )
                            .ravel()
                            .tolist(),
                        )
                    )
        print(m, "complete")
    (site / "data.js").write_text("window.samples=" + json.dumps(samples, default=float) + ";")
    html = Path("tools/research-dashboard/index.html")
    if html.exists():
        shutil.copy(html, site)
    dest = Path("experiments/phase-2") / ("full-events.csv" if full else "events.csv")
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f, sorted(set().union(*(r.keys() for r in rows))))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    main(parser.parse_args().full)
