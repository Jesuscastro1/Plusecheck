"""Validate identical learning updates and time staging on a representative CUDA batch grid."""

import json
import time
from pathlib import Path

import torch
from full_source import training_batches, validation_loss
from pulsecheck_ml.models.spatial import SpatialAE
from pulsecheck_ml.training.loop import prepare_device, seed_everything
from screen import REG


def trial(staged, device, x, y):
    seed_everything(42)
    net = SpatialAE(**REG["V2.2"][2]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    torch.cuda.reset_peak_memory_stats(device)
    durations = []
    history = []
    for _ in range(4):
        torch.cuda.synchronize()
        start = time.perf_counter()
        net.train()
        for b in training_batches(x, staged):
            opt.zero_grad()
            (net(b) - b).square().mean().backward()
            opt.step()
        net.eval()
        with torch.inference_mode():
            if staged:
                loss = validation_loss(net, y)
            else:
                loss = sum(float((net(b) - b).square().sum()) for b in y.split(64)) / y.numel()
        history.append(loss)
        durations.append(time.perf_counter() - start)
    return dict(
        staged=staged,
        seconds=durations,
        validation=history,
        peak_mib=torch.cuda.max_memory_allocated(device) / 2**20,
    ), {k: v.cpu() for k, v in net.state_dict().items()}


if __name__ == "__main__":
    seed_everything(42)
    device = prepare_device("cuda", 0.5)
    x = torch.randn(648 * 19, 1, 128, 32, device=device)
    y = torch.randn(216 * 19, 1, 128, 32, device=device)
    a, base = trial(False, device, x, y)
    print(a)
    b, staged = trial(True, device, x, y)
    print(b)
    assert a["validation"] == b["validation"]
    for k, v in base.items():
        torch.testing.assert_close(v, staged[k], rtol=0, atol=0)
    Path("experiments/phase-2/staging.json").write_text(json.dumps([a, b], indent=2))
    print("All parameters, BN buffers and validation losses identical")
