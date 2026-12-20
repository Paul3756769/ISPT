#!/usr/bin/env python3
"""Generate JSON configs for Experiment 05: LJC-38 WHAM phase-space comparison (4 x 10 runs)."""

from __future__ import annotations

import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))

from _common import build_base_config, make_ladder, make_step_sizes, write_config  # noqa: E402

CONFIGS_DIR = EXP_DIR / "configs"


def setup() -> list[Path]:
    # Identical physical parameters across all four algorithms
    betas = make_ladder(beta_max=20.0, beta_min=3.125, n_replicas=42, mode="geometric")
    step_sizes = make_step_sizes(betas, step_cold=0.02, step_hot=0.12, step_scalar=None, exponent=0.5)

    # 2 PT with different swap rates + 2 different PINS algorithms (disjoint seed blocks)
    specs = [
        ("pt_005", "pt", 4, 100001, {"swap_rate": 0.05}),
        ("pt_100", "pt", 4, 200001, {"swap_rate": 1.0}),
        ("pins_f4", "pins", 4, 300001, {}),
        ("pins_d4", "pins_dual", 4, 400001, {}),
    ]
    paths: list[Path] = []
    for name, algo, block_size, seed, extra in specs:
        compile_params = {
            "dim": 3,
            "c_size": 38,
            "n_replicas": 42,
            "block_size": block_size,
            "moves_per_update": 38,
        }
        parameters = {
            "dim": 3,
            "c_size": 38,
            "n_replicas": 42,
            "moves_per_update": 38,
            "betas": betas,
            "step_sizes": step_sizes,
            "box_size": 2.65,
            "n_measurements": 50000,
            "updates_per_measurement": 20,
            "seed": seed,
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
