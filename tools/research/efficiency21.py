"""Measure the matched CPU map and score paths after selection is frozen."""

import csv

import numpy as np
import torch
from data21 import data
from dense21 import counts, measure
from floors21 import DEST
from run21 import BASE, KEYS, Context, config, model, write


def read(name):
    with (DEST / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    auc = {
        r["model"]: float(r["macro"])
        for r in read("comparison")
        if r["stage"] == "corrected" and r["method"] == "mean"
    }
    events = {
        r["model"]: r
        for r in read("localization")
        if r["machine"] == r["kind"] == r["ms"] == "all" and r["band"] == "eligible"
    }
    results = []
    for k in ["Source MAD", *KEYS]:
        cfg = config("V2" if k == "Source MAD" else k)
        train, _, _, test, _ = data("fan", "id_00", cfg)
        raw = torch.tensor(test[:1])
        if k == "Source MAD":
            center = np.median(train, axis=(0, 2))[:, None]
            scale = np.maximum(np.median(abs(train - center), axis=(0, 2))[:, None], 1e-6)
            mu, sd = torch.tensor(center), torch.tensor(scale)

            def baseline(raw=raw, mu=mu, sd=sd):
                heat = ((raw - mu) / sd).abs()
                return heat, heat.flatten().topk(int(np.ceil(0.05 * heat.numel()))).values.mean()

            median, p95 = measure(baseline)
            info = dict(
                parameters=0, weight_bytes=0, latent_values=0, macs_per_window=0, macs_per_clip=0
            )
            a = next(
                float(r["macro"])
                for r in read("comparison")
                if r["stage"] == "floor" and r["model"] == "mad_top5"
            )
        else:
            net, width, hop = model(k)
            state = torch.load(
                BASE / "runs" / f"{k}_fan_id_00_42" / "best.pt",
                weights_only=True,
                map_location="cpu",
            )
            net.load_state_dict(state["weights"])
            net.eval()
            ctx = Context(raw, width, hop, k == "Drop")
            info = counts(net, ctx.windows(raw).index_select(1, ctx.indices).flatten(0, 1)[:, None])

            def forward(raw=raw, net=net, state=state, ctx=ctx):
                x = (raw - state["mu"]) / state["sd"]
                if ctx.drop:
                    x = torch.nn.functional.pad(torch.cat([x[:, :2], x[:, 4:]], 1), (0, 0, 0, 2))
                heat = ctx.maps(net, x)
                return heat, heat.mean()

            median, p95 = measure(forward)
            a = auc[k]
        f = float(events[k]["f1"])
        results.append(
            dict(
                model=k,
                **info,
                median_ms=median,
                p95_ms=p95,
                auc=a,
                f1=f,
                clean_fa_min=events[k]["clean_fa_min"],
                excess_auc_per_ms=(a - 0.5) / median,
                f1_per_ms=f / median,
            )
        )
    write(DEST / "efficiency.csv", results)


if __name__ == "__main__":
    main()
