#!/usr/bin/env python3
"""Compile (cached) and run 4 methods x 10 runs for Experiment 05: LJC-38 WHAM comparison."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))

from _common import add_common_run_args, compile_and_run, execute_notebook  # noqa: E402

CONFIGS_DIR = EXP_DIR / "configs"
DATA_DIR = EXP_DIR / "data"
NAMES = ["pt_005", "pt_100", "pins_f4", "pins_d4"]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Experiment 05: 4-method x 10-run LJC-38 WHAM phase-space comparison."
    )
    add_common_run_args(parser)
    parser.set_defaults(samples=10)
    args = parser.parse_args()

    if not all((CONFIGS_DIR / f"{n}.json").exists() for n in NAMES):
        subprocess.run([sys.executable, str(EXP_DIR / "setup.py")], check=True)

    # Keep all 10 runs per method even in --quick mode so 5v5 and 10v10 statistics run end-to-end
    overrides = ["n_measurements=400", "updates_per_measurement=10"] if args.quick else []
    for name in NAMES:
        compile_and_run(
            CONFIGS_DIR / f"{name}.json",
            DATA_DIR / name,
            samples=args.samples,
            threads=args.threads,
            seed=args.seed,
            profile=args.profile,
            overrides=overrides,
            compile_only=args.compile_only,
            force_rebuild=args.force_rebuild,
        )

    if args.analyze and not args.compile_only:
        execute_notebook(EXP_DIR / "analysis.ipynb")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
