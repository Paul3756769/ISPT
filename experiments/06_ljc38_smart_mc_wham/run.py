#!/usr/bin/env python3
"""Compile (cached) and run 4 methods x 10 runs for Experiment 06: LJC-38 Smart MC WHAM comparison."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
SMC_RUNNER = REPO_ROOT / "scripts" / "run_smart_mc_new.py"
sys.path.insert(0, str(EXP_DIR.parent))

from _common import add_common_run_args, execute_notebook  # noqa: E402

CONFIGS_DIR = EXP_DIR / "configs"
DATA_DIR = EXP_DIR / "data"
NAMES = ["pt_005", "pt_100", "pins_f4", "pins_d4"]


def run_smc_config(
    config_path: Path,
    out_dir: Path,
    *,
    samples: int,
    threads: int | None,
    seed: int | None,
    profile: str,
    overrides: list[str],
    compile_only: bool,
    force_rebuild: bool,
) -> None:
    cmd = [
        sys.executable,
        str(SMC_RUNNER),
        "run",
        str(config_path),
        "--out",
        str(out_dir),
        "--samples",
        str(samples),
        "--profile",
        profile,
    ]
    if threads is not None:
        cmd += ["--threads", str(threads)]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    if compile_only:
        cmd.append("--compile-only")
    if force_rebuild:
        cmd.append("--force-rebuild")
    for ov in overrides:
        cmd += ["--override", ov]
    subprocess.run(cmd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Experiment 06: 4-method x 10-run LJC-38 Smart MC (RDF 1978) WHAM comparison."
    )
    add_common_run_args(parser)
    parser.set_defaults(samples=10)
    args = parser.parse_args()

    if not all((CONFIGS_DIR / f"{n}.json").exists() for n in NAMES):
        subprocess.run([sys.executable, str(EXP_DIR / "setup.py")], check=True)

    # Keep all 10 runs per method even in --quick mode so both 5v5 and 10v10 stats run end-to-end
    overrides = ["n_measurements=400", "updates_per_measurement=10"] if args.quick else []
    for name in NAMES:
        run_smc_config(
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
