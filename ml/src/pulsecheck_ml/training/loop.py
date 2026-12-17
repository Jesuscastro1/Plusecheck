"""Deterministic CPU/CUDA training with bounded GPU memory and duty cycle."""

from __future__ import annotations

import os
import random
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pulsecheck_ml.data.dataset import PatchDataset
from pulsecheck_ml.models.conv_ae import ConvAutoencoder
from torch import Tensor
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

CPU = torch.device("cpu")


def seed_everything(seed: int, threads: int = 2) -> None:
    # Required by cuBLAS for deterministic kernels; must be set before CUDA initializes.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def prepare_device(device: str, memory_fraction: float) -> torch.device:
    """Resolve the device and cap this process's share of GPU memory."""
    if device == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; install with `--extra cu128`")
    resolved = torch.device(device)
    if resolved.index is None:
        resolved = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(memory_fraction, resolved)
    return resolved


def epoch_loss(
    model: ConvAutoencoder,
    loader: DataLoader[Tensor],
    optimizer: torch.optim.Optimizer | None,
    device: torch.device = CPU,
    duty_cycle: float = 1.0,
) -> float:
    model.train(optimizer is not None)
    total, count = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for cpu_batch in loader:
            started = time.perf_counter()
            batch = cpu_batch.to(device)
            output = model(batch)
            loss = (output - batch).square().mean()
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += float(loss.detach()) * batch.shape[0]
            count += batch.shape[0]
            if duty_cycle < 1.0:
                # float(loss) above synchronized the GPU, so elapsed is real work time.
                busy = time.perf_counter() - started
                time.sleep(busy * (1.0 / duty_cycle - 1.0))
    if not count:
        raise ValueError("Empty training or validation loader")
    return total / count


def train_model(
    train: PatchDataset,
    validation: PatchDataset,
    output: Path,
    *,
    seed: int,
    threads: int,
    batch_size: int,
    learning_rate: float,
    epochs: int,
    patience: int,
    channels: list[int] | None = None,
    init_weights: dict[str, Tensor] | None = None,
    device: torch.device = CPU,
    duty_cycle: float = 1.0,
) -> tuple[ConvAutoencoder, list[dict[str, Any]]]:
    seed_everything(seed, threads)
    model = ConvAutoencoder(channels or (8, 4))
    if init_weights is not None:
        model.load_state_dict(init_weights)  # strict: architecture must match
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train, batch_size=batch_size, shuffle=True, generator=generator, num_workers=0
    )
    validation_loader = DataLoader(validation, batch_size=batch_size, num_workers=0)
    best_loss, stale = float("inf"), 0
    best_weights = deepcopy(model.state_dict())
    history = []
    with SummaryWriter(str(output / "tensorboard")) as writer:
        for epoch in range(epochs):
            training_loss = epoch_loss(model, train_loader, optimizer, device, duty_cycle)
            validation_loss = epoch_loss(model, validation_loader, None, device, duty_cycle)
            if not np.isfinite([training_loss, validation_loss]).all():
                raise ValueError("Non-finite training loss")
            history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": training_loss,
                    "validation_loss": validation_loss,
                }
            )
            writer.add_scalar("loss/train", training_loss, epoch)
            writer.add_scalar("loss/validation", validation_loss, epoch)
            if validation_loss < best_loss:
                best_loss, stale = validation_loss, 0
                best_weights = deepcopy(model.state_dict())
                torch.save(best_weights, output / "best.pt")
            else:
                stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_weights)
    model.eval()
    return model, history
