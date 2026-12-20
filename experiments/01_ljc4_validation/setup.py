#!/usr/bin/env python3
"""Generate JSON parameter files for Experiment 01: LJC-4 literature validation."""

from __future__ import annotations

import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))

from _common import build_base_config, write_config  # noqa: E402

CONFIGS_DIR = EXP_DIR / "configs"
BETAS = [20.00, 16.67, 12.50, 10.00]
STEP_SIZES = [0.03, 0.04, 0.05, 0.07]


def setup() -> list[Path]:
    paths: list[Path] = []
    specs = [
        ("pt", "pt", 2, {"swap_rate": 0.1}),
        ("pins_f2", "pins", 2, {}),
        ("pins_d2", "pins_dual", 2, {}),
        ("pins_d3", "pins_dual", 3, {}),
    ]
    for name, algo, block_size, extra in specs:
        compile_params = {
            "dim": 3,
            "c_size": 4,
            "n_replicas": 4,
            "block_size": block_size,
            "moves_per_update": 1,
        }
        parameters = {
            "dim": 3,
            "c_size": 4,
            "n_replicas": 4,
            "moves_per_update": 1,
            "betas": BETAS,
            "step_sizes": STEP_SIZES,
            "box_size": 2.5,
            "n_measurements": 80000,
            "updates_per_measurement": 4,
            "seed": 42,
            **extra,
        }
        cfg = build_base_config(
            model="ljc",
            algo=algo,
            experiment="equilibrium",
            compile_params=compile_params,
            parameters=parameters,
        )
        paths.append(write_config(CONFIGS_DIR / f"{name}.json", cfg))
    return paths


if __name__ == "__main__":
    setup()
