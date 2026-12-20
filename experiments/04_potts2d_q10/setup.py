#!/usr/bin/env python3
"""Generate JSON parameter files for Experiment 04: 2D Q=10 Potts (PT vs. PINS-D)."""

from __future__ import annotations

import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))

from _common import build_base_config, make_ladder, write_config  # noqa: E402

CONFIGS_DIR = EXP_DIR / "configs"


def setup() -> list[Path]:
    # Critical point for 2D Q=10 Potts (bond energy -delta): beta_c = ln(1 + sqrt(10)) ~= 1.42606
    betas = make_ladder(beta_max=1.75, beta_min=1.15, n_replicas=12, mode="linear")

    specs = [
        ("pt", "pt", 4, {"swap_rate": 0.25}),
        ("pins_d4", "pins_dual", 4, {}),
    ]
    paths: list[Path] = []
    for name, algo, block_size, extra in specs:
        compile_params = {
            "dim": 2,
            "L": 16,
            "Q": 10,
            "n_replicas": 12,
            "block_size": block_size,
            "moves_per_update": 256,
        }
        parameters = {
            "dim": 2,
            "L": 16,
            "Q": 10,
            "J": 1.0,
            "n_replicas": 12,
            "moves_per_update": 256,
            "betas": betas,
            "n_measurements": 2000,
            "updates_per_measurement": 5,
            "seed": 42,
            **extra,
        }
        cfg = build_base_config(
            model="potts",
            algo=algo,
            experiment="equilibrium",
            compile_params=compile_params,
            parameters=parameters,
        )
        paths.append(write_config(CONFIGS_DIR / f"{name}.json", cfg))
    return paths


if __name__ == "__main__":
    setup()
