"""Sensitivity analysis for the two pre-specified references, no model selection."""

import screen
import torch

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
torch.cuda.set_per_process_memory_fraction(0.2, 0)
for target in ["id_04", "id_00", "id_02"]:
    for model in ["V2", "V3.1"]:
        for machine in ["fan", "pump"]:
            for seed in [42, 1337, 2026]:
                screen.run(model, machine, target, seed, "cuda")
