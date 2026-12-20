#!/usr/bin/env python3
"""Generate JSON configs for Experiment 06: LJC-38 Smart MC (RDF 1978) WHAM comparison (4 x 10 runs)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_smart_mc_new import make_ladder, make_step_As, safe_write_config  # noqa: E402

CONFIGS_DIR = EXP_DIR / "configs"


def setup(*, force: bool = False) -> list[Path]:
    # Identical physical parameters to Experiment 05 (42-replica LJ38)
    betas = make_ladder(beta_max=20.0, beta_min=3.125, n_replicas=42, mode="geometric")
    # Calibrated on 42-replica LJ38: flat 62%-72% acceptance across all 42 temperatures
    step_As = make_step_As(betas, A_scalar=None, A_cold=4.0e-5, A_hot=2.0e-4, exponent=1.0)

    # 2 PT with different swap rates + 2 different PINS algorithms (disjoint seed blocks)
    specs = [
        ("pt_005", "pt", 4, 110001, {"swap_rate": 0.05}),
        ("pt_100", "pt", 4, 210001, {"swap_rate": 1.0}),
        ("pins_f4", "pins", 4, 310001, {}),
        ("pins_d4", "pins_dual", 4, 410001, {}),
    ]
    paths: list[Path] = []
    for name, algo, block_size, seed, extra in specs:
        cfg = {
            "model": "ljc_smart_mc",
            "algorithm": algo,
            "experiment": "equilibrium",
            "data_format": {"delimiter": ";", "comment": "#"},
            "compile_params": {
                "dim": 3,
                "c_size": 38,
                "n_replicas": 42,
                "block_size": block_size,
                "moves_per_update": 2,
            },
            "parameters": {
                "dim": 3,
                "c_size": 38,
                "n_replicas": 42,
                "moves_per_update": 2,
                "betas": betas,
                "As": step_As,
                "box_size": 2.65,
                "n_measurements": 2500,
                "updates_per_measurement": 20,
                "seed": seed,
                **extra,
            },
        }
        path = CONFIGS_DIR / f"{name}.json"
        safe_write_config(path, cfg, force=force)
        paths.append(path)
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate configs for Experiment 06 (non-destructive).")
    parser.add_argument("--force", action="store_true", help="Archive existing differing configs and overwrite.")
    args = parser.parse_args()
    setup(force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
