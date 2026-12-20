#!/usr/bin/env python3
"""Meta-compiler, config generator, and cached runner for specialized C++23 MC binaries.

Performance-critical parameters (model, algorithm, experiment, dim, c_size/L/Q,
n_replicas, block_size, moves_per_update) are compiled as static template constants
and cached under build/bin/. Runtime parameters (betas, per-replica step_sizes,
swap_rate, measurement counts, seed) can be varied freely without recompiling.

Subcommands:
  gen-config   Generate a complete JSON parameter file (including beta ladder &
               per-replica step_sizes) with zero manual array typing.
  run          Compile (or reuse cached) specialized binary and execute a run,
               writing data files + run_meta.json into runs/<name>_<timestamp>/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
CPP_DIR = REPO_ROOT / "cpp"
BUILD_BIN_DIR = REPO_ROOT / "build" / "bin"


def make_ladder(beta_max: float, beta_min: float, n_replicas: int, mode: str) -> List[float]:
    if n_replicas < 2:
        return [round(beta_max, 12)]
    if mode == "geometric":
        # Geometric in inverse temperature (equivalently geometric in T)
        ratio = (beta_min / beta_max) ** (1.0 / (n_replicas - 1))
        return [round(beta_max * (ratio ** i), 12) for i in range(n_replicas)]
    if mode == "linear":
        step = (beta_min - beta_max) / (n_replicas - 1)
        return [round(beta_max + i * step, 12) for i in range(n_replicas)]
    if mode == "uniform_t":
        t_min = 1.0 / beta_max
        t_max = 1.0 / beta_min
        dt = (t_max - t_min) / (n_replicas - 1)
        return [round(1.0 / (t_min + i * dt), 12) for i in range(n_replicas)]
    raise ValueError(f"Unsupported ladder mode: {mode}")


def make_step_sizes(
    betas: List[float],
    step_cold: float | None,
    step_hot: float | None,
    step_scalar: float | None,
    exponent: float = 0.5,
) -> List[float]:
    """Generate per-replica Metropolis step sizes scaled smoothly as T^exponent."""
    if step_scalar is not None and (step_cold is None and step_hot is None):
        return [round(step_scalar, 8)] * len(betas)
    if step_cold is None:
        step_cold = 0.025
    if step_hot is None:
        step_hot = step_cold * 4.0
    if len(betas) <= 1 or math.isclose(betas[0], betas[-1]):
        return [round(step_cold, 8)] * len(betas)

    t_vals = [1.0 / b for b in betas]
    t_lo = min(t_vals)
    t_hi = max(t_vals)
    # Power-law interpolation between cold (t_lo -> step_cold) and hot (t_hi -> step_hot)
    sizes: List[float] = []
    for t in t_vals:
        u = (t ** exponent - t_lo ** exponent) / (t_hi ** exponent - t_lo ** exponent)
        s = step_cold + u * (step_hot - step_cold)
        sizes.append(round(s, 6))
    return sizes


def cmd_gen_config(args: argparse.Namespace) -> int:
    betas = make_ladder(args.beta_max, args.beta_min, args.n_replicas, args.ladder)
    compile_params: Dict[str, Any] = {
        "dim": args.dim,
        "n_replicas": args.n_replicas,
        "block_size": args.block_size,
        "moves_per_update": args.moves_per_update,
    }
    parameters: Dict[str, Any] = {
        "dim": args.dim,
        "n_replicas": args.n_replicas,
        "moves_per_update": args.moves_per_update,
    }

    if args.model == "ljc":
        compile_params["c_size"] = args.c_size
        parameters["c_size"] = args.c_size
        parameters["box_size"] = args.box_size
        step_sizes = make_step_sizes(
            betas, args.step_size_cold, args.step_size_hot, args.step_size, args.step_exponent
        )
        parameters["step_sizes"] = step_sizes
    else:
        compile_params["L"] = args.L
        compile_params["Q"] = args.Q
        parameters["L"] = args.L
        parameters["Q"] = args.Q
        parameters["J"] = args.J

    if args.algo == "pt":
        parameters["swap_rate"] = args.swap_rate

    if args.experiment == "equilibrium":
        parameters["betas"] = betas
        parameters["n_measurements"] = args.n_measurements
        parameters["updates_per_measurement"] = args.updates_per_measurement
    else:
        b2_max = args.beta2_max if args.beta2_max is not None else args.beta_max
        b2_min = args.beta2_min if args.beta2_min is not None else args.beta_min
        betas2 = make_ladder(b2_max, b2_min, args.n_replicas, args.ladder)
        parameters["betas_1"] = betas
        parameters["betas_2"] = betas2
        if args.model == "ljc":
            parameters["step_sizes_2"] = make_step_sizes(
                betas2, args.step_size_cold, args.step_size_hot, args.step_size, args.step_exponent
            )
        parameters["n_cycles"] = args.n_cycles
        parameters["n_measurements_1"] = args.n_measurements
        parameters["n_measurements_2"] = args.n_measurements_2 or args.n_measurements
        parameters["updates_per_measurement_1"] = args.updates_per_measurement
        parameters["updates_per_measurement_2"] = args.updates_per_measurement_2 or args.updates_per_measurement
        parameters["updates_equilibration"] = args.updates_equilibration

    if args.seed is not None:
        parameters["seed"] = args.seed

    cfg = {
        "model": args.model,
        "algorithm": args.algo,
        "experiment": args.experiment,
        "data_format": {"delimiter": ";", "comment": "#"},
        "compile_params": compile_params,
        "parameters": parameters,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote config -> {out_path}")
    return 0


def compute_cpp_source_hash() -> str:
    h = hashlib.sha256()
    paths = sorted(
        list((CPP_DIR / "include").rglob("*.hpp"))
        + list((CPP_DIR / "src").rglob("*.cpp"))
        + list((CPP_DIR / "apps").rglob("*.cpp"))
    )
    for p in paths:
        if "nlohmann" in p.parts:
            continue
        h.update(str(p.relative_to(REPO_ROOT)).encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def profile_flags(profile: str) -> List[str]:
    if profile == "release":
        return ["-O3", "-march=native", "-flto", "-DNDEBUG"]
    if profile == "debug":
        return ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
    if profile == "tsan":
        return ["-O1", "-g", "-fsanitize=thread", "-fno-omit-frame-pointer"]
    raise ValueError(f"Unknown build profile: {profile}")


def binary_spec(cfg: Dict[str, Any], profile: str, cxx: str) -> tuple[Path, List[str], Dict[str, Any]]:
    model = cfg["model"]
    algo = cfg["algorithm"]
    exp = cfg["experiment"]
    cp = dict(cfg["compile_params"])
    if algo == "full_ispt":
        cp["block_size"] = cp["n_replicas"]

    src_hash = compute_cpp_source_hash()
    key_obj = {
        "model": model,
        "algorithm": algo,
        "experiment": exp,
        "compile_params": cp,
        "profile": profile,
        "cxx": cxx,
        "src_hash": src_hash,
    }
    short_hash = hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode("utf-8")).hexdigest()[:10]

    if model == "ljc":
        tag = f"ljc_{algo}_{exp}_d{cp['dim']}_c{cp['c_size']}_r{cp['n_replicas']}_b{cp['block_size']}_m{cp['moves_per_update']}"
    elif model == "potts":
        tag = f"potts_{algo}_{exp}_d{cp['dim']}_L{cp['L']}_Q{cp['Q']}_r{cp['n_replicas']}_b{cp['block_size']}_m{cp['moves_per_update']}"
    else:
        raise ValueError(f"Unknown model: {model}")

    bin_path = BUILD_BIN_DIR / f"{tag}_{profile}_{short_hash}"

    defines = [
        f'-DMC_CFG_ALGO_NAME="{algo}"',
        f"-DMC_CFG_DIM={cp['dim']}",
        f"-DMC_CFG_N_REPLICAS={cp['n_replicas']}",
        f"-DMC_CFG_BLOCK_SIZE={cp['block_size']}",
        f"-DMC_CFG_MOVES_PER_UPDATE={cp['moves_per_update']}",
    ]
    if model == "potts":
        defines += ["-DMC_MODEL_POTTS", f"-DMC_CFG_L_SIZE={cp['L']}", f"-DMC_CFG_Q_STATES={cp['Q']}"]
    else:
        defines += ["-DMC_MODEL_LJC", f"-DMC_CFG_C_SIZE={cp['c_size']}"]

    if exp == "relaxation":
        defines.append("-DMC_EXP_RELAXATION")
    else:
        defines.append("-DMC_EXP_EQUILIBRIUM")

    cmd = [
        cxx,
        "-std=c++23",
        "-Wall",
        "-Wextra",
        "-fopenmp",
        *profile_flags(profile),
        *defines,
        f"-I{CPP_DIR / 'include'}",
        str(CPP_DIR / "apps" / "runner.cpp"),
        str(CPP_DIR / "src" / "io" / "json_tools.cpp"),
        str(CPP_DIR / "src" / "io" / "data_reader.cpp"),
        "-o",
        str(bin_path),
    ]
    return bin_path, cmd, key_obj


def parse_override_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def git_commit_short() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def cmd_run(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    # Apply runtime overrides (never mutating compile_params)
    for item in args.override:
        if "=" not in item:
            raise ValueError(f"Invalid --override '{item}'; expected key=value.")
        key, raw_val = item.split("=", 1)
        cfg["parameters"][key.strip()] = parse_override_value(raw_val.strip())

    cxx = args.cxx or shutil.which("g++") or "g++"
    bin_path, compile_cmd, key_obj = binary_spec(cfg, args.profile, cxx)
    BUILD_BIN_DIR.mkdir(parents=True, exist_ok=True)

    cache_hit = bin_path.exists() and not args.force_rebuild
    compile_seconds = 0.0
    if not cache_hit:
        print(f"[build] Compiling specialized binary -> {bin_path.name}")
        if args.dry_run:
            print(" ".join(compile_cmd))
        else:
            t0 = time.perf_counter()
            proc = subprocess.run(compile_cmd, check=False)
            compile_seconds = time.perf_counter() - t0
            if proc.returncode != 0:
                return proc.returncode
            print(f"[build] Done in {compile_seconds:.2f} s")
    else:
        print(f"[cache] Reusing binary -> {bin_path.name}")

    if args.compile_only:
        return 0

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.out) if args.out else (REPO_ROOT / "runs" / f"{cfg_path.stem}_{timestamp}")
    run_dir.mkdir(parents=True, exist_ok=True)
    meta_path = run_dir / "run_meta.json"

    tmp_cfg_path: Path | None = None
    exec_cfg_path = cfg_path
    if args.override:
        fd, tmp_name = tempfile.mkstemp(prefix="mc_cfg_", suffix=".json")
        os.close(fd)
        tmp_cfg_path = Path(tmp_name)
        tmp_cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        exec_cfg_path = tmp_cfg_path

    run_cmd = [str(bin_path), str(exec_cfg_path), "-data", str(run_dir), "-n", str(args.samples), "-meta", str(meta_path)]
    if args.seed is not None:
        run_cmd += ["-seed", str(args.seed)]

    env = os.environ.copy()
    if args.threads is not None:
        env["OMP_NUM_THREADS"] = str(args.threads)

    print(f"[run] Output dir -> {run_dir}")
    if args.dry_run:
        print(" ".join(run_cmd))
        return 0

    try:
        proc = subprocess.run(run_cmd, env=env, check=False)
        if proc.returncode != 0:
            return proc.returncode
    finally:
        if tmp_cfg_path is not None and tmp_cfg_path.exists():
            tmp_cfg_path.unlink()

    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["git_commit"] = git_commit_short()
        meta["binary_path"] = str(bin_path.relative_to(REPO_ROOT))
        meta["cache_hit"] = cache_hit
        meta["compile_seconds"] = round(compile_seconds, 4)
        meta["compile_command"] = compile_cmd
        meta["omp_num_threads"] = args.threads
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"[meta] Saved -> {meta_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compile-time specialized MC meta-compiler & runner.")
    sub = parser.add_subparsers(dest="command", required=True)

    # gen-config
    gc = sub.add_parser("gen-config", help="Generate JSON parameter config with ladders & per-replica step sizes.")
    gc.add_argument("--out", required=True, help="Output JSON path (e.g. configs/ljc38_pt.json)")
    gc.add_argument("--model", choices=["ljc", "potts"], default="ljc")
    gc.add_argument("--algo", choices=["pt", "pins", "pins_dual", "full_ispt"], default="pt")
    gc.add_argument("--experiment", choices=["equilibrium", "relaxation"], default="equilibrium")
    gc.add_argument("--dim", type=int, default=3)
    gc.add_argument("--c-size", type=int, default=38, help="LJC atom count")
    gc.add_argument("--L", type=int, default=16, help="Potts lattice side length")
    gc.add_argument("--Q", type=int, default=10, help="Potts number of spin states")
    gc.add_argument("--J", type=float, default=1.0, help="Potts coupling constant")
    gc.add_argument("--n-replicas", type=int, required=True)
    gc.add_argument("--block-size", type=int, default=4, help="PINS/PINS_DUAL block size")
    gc.add_argument("--moves-per-update", type=int, default=1)
    gc.add_argument("--beta-max", type=float, required=True)
    gc.add_argument("--beta-min", type=float, required=True)
    gc.add_argument("--beta2-max", type=float, default=None, help="Relaxation ladder 2 beta_max")
    gc.add_argument("--beta2-min", type=float, default=None, help="Relaxation ladder 2 beta_min")
    gc.add_argument("--ladder", choices=["geometric", "linear", "uniform_t"], default="geometric")
    gc.add_argument("--box-size", type=float, default=2.65)
    gc.add_argument("--step-size", type=float, default=None, help="Uniform step_size (overridden by cold/hot)")
    gc.add_argument("--step-size-cold", type=float, default=None, help="Step size at coldest temperature")
    gc.add_argument("--step-size-hot", type=float, default=None, help="Step size at hottest temperature")
    gc.add_argument("--step-exponent", type=float, default=0.5, help="T^exponent interpolation for step_sizes")
    gc.add_argument("--swap-rate", type=float, default=0.1)
    gc.add_argument("--n-measurements", type=int, default=2000)
    gc.add_argument("--n-measurements-2", type=int, default=None)
    gc.add_argument("--updates-per-measurement", type=int, default=10)
    gc.add_argument("--updates-per-measurement-2", type=int, default=None)
    gc.add_argument("--n-cycles", type=int, default=100)
    gc.add_argument("--updates-equilibration", type=int, default=0)
    gc.add_argument("--seed", type=int, default=None)
    gc.set_defaults(func=cmd_gen_config)

    # run
    rn = sub.add_parser("run", help="Compile/cache and execute a specialized simulation binary.")
    rn.add_argument("config", help="Path to JSON config file")
    rn.add_argument("--out", default=None, help="Output run directory (default: runs/<stem>_<timestamp>)")
    rn.add_argument("--samples", type=int, default=1)
    rn.add_argument("--seed", type=int, default=None)
    rn.add_argument("--threads", type=int, default=None, help="OMP_NUM_THREADS override")
    rn.add_argument("--profile", choices=["release", "debug", "tsan"], default="release")
    rn.add_argument("--cxx", default=None)
    rn.add_argument("--override", action="append", default=[], help="Runtime override key=value (repeatable)")
    rn.add_argument("--compile-only", action="store_true")
    rn.add_argument("--force-rebuild", action="store_true")
    rn.add_argument("--dry-run", action="store_true")
    rn.set_defaults(func=cmd_run)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
