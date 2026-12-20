#!/usr/bin/env python3
"""Generate JSON parameter files for Experiment 02: LJC-13 periodic relaxation (Thesis Sec. 4.2)."""

from __future__ import annotations

import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))

from _common import build_base_config, make_step_sizes, write_config  # noqa: E402

CONFIGS_DIR = EXP_DIR / "configs"
BETAS_LOW = [12.50, 8.33, 6.25, 5.00]
BETAS_HIGH = [3.13, 3.03, 2.94, 2.86]


def setup() -> list[Path]:
    paths: list[Path] = []
    step_sizes_1 = make_step_sizes(BETAS_LOW, step_cold=0.04, step_hot=0.08, step_scalar=None)
    step_sizes_2 = make_step_sizes(BETAS_HIGH, step_cold=0.09, step_hot=0.11, step_scalar=None)

    specs = [
        ("metropolis", "pt", 2, {"swap_rate": 0.0}),
        ("pt_005", "pt", 2, {"swap_rate": 0.005}),
        ("pt_100", "pt", 2, {"swap_rate": 1.0}),
        ("pins_f3", "pins", 3, {}),
        ("full_ispt", "full_ispt", 4, {}),
    ]
    for name, algo, block_size, extra in specs:
        compile_params = {
            "dim": 3,
            "c_size": 13,
            "n_replicas": 4,
            "block_size": block_size,
            "moves_per_update": 13,
        }
        parameters = {
            "dim": 3,
            "c_size": 13,
            "n_replicas": 4,
            "moves_per_update": 13,
            "betas_1": BETAS_LOW,
            "betas_2": BETAS_HIGH,
            "step_sizes": step_sizes_1,
            "step_sizes_2": step_sizes_2,
            "box_size": 2.5,
            "n_cycles": 200,
            "n_measurements_1": 500,
            "n_measurements_2": 500,
            "updates_per_measurement_1": 10,
            "updates_per_measurement_2": 10,
            "updates_equilibration": 0,
            "seed": 42,
            **extra,
        }
        cfg = build_base_config(
            model="ljc",
            algo=algo,
            experiment="relaxation",
            compile_params=compile_params,
            parameters=parameters,
        )
        paths.append(write_config(CONFIGS_DIR / f"{name}.json", cfg))
    return paths


if __name__ == "__main__":
    setup()
