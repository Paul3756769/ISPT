#!/usr/bin/env python3
"""Compile (cached) and run all C++23 binaries for Experiment 01: LJC-4 validation."""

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
NAMES = ["pt", "pins_f2", "pins_d2", "pins_d3"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Experiment 01: LJC-4 literature validation.")
    add_common_run_args(parser)
    args = parser.parse_args()

    if not all((CONFIGS_DIR / f"{n}.json").exists() for n in NAMES):
        subprocess.run([sys.executable, str(EXP_DIR / "setup.py")], check=True)

    overrides = ["n_measurements=20000", "updates_per_measurement=4"] if args.quick else []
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
