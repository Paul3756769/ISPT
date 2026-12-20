#!/usr/bin/env python3
"""Meta-compiler, config generator, and non-destructive runner for LJC Smart MC binaries.

Implements Rossky, Doll, & Friedman (1978) Smart Monte Carlo compiled from
cpp/apps/runner_smart_mc_new.cpp and cached under build/bin/.
Includes non-destructive protection matching scripts/run_langevin_new.py:
  - gen-config preserves existing differing configs unless --force is given
    (and archives the old config under _archive/ when forced).
  - run archives any existing run directory containing run_meta.json or .dat
    files under <out.parent>/_archive/<name>_<timestamp>/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
CPP_DIR = REPO_ROOT / "cpp"
BUILD_BIN_DIR = REPO_ROOT / "build" / "bin"


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")[:19]


def make_ladder(beta_max: float, beta_min: float, n_replicas: int, mode: str) -> List[float]:
    if n_replicas < 2:
        return [round(beta_max, 12)]
    if mode == "geometric":
        ratio = (beta_min / beta_max) ** (1.0 / (n_replicas - 1))
        return [round(beta_max * (ratio ** i), 12) for i in range(n_replicas)]
    if mode == "linear":
        step = (beta_min - beta_max) / (n_replicas - 1)
        return [round(beta_max + i * step, 12) for i in range(n_replicas)]
    if mode == "uniform_t":
        t_min, t_max = 1.0 / beta_max, 1.0 / beta_min
        dt = (t_max - t_min) / (n_replicas - 1)
        return [round(1.0 / (t_min + i * dt), 12) for i in range(n_replicas)]
    raise ValueError(f"Unsupported ladder mode: {mode}")


def make_step_As(
    betas: List[float],
    A_scalar: float | None,
    A_cold: float | None,
    A_hot: float | None,
    exponent: float = 1.0,
) -> float | List[float]:
    """Scale Brownian step parameter A = D*dt smoothly with T^exponent (default linear in T)."""
    if A_cold is None and A_hot is None:
        return round(2.0e-4 if A_scalar is None else A_scalar, 10)
    lo = 1.5e-4 if A_cold is None else A_cold
    hi = 4.0e-4 if A_hot is None else A_hot
    if len(betas) <= 1 or math.isclose(betas[0], betas[-1]):
        return round(lo, 10)
    t_vals = [1.0 / b for b in betas]
    t_lo, t_hi = min(t_vals), max(t_vals)
    out: List[float] = []
    for t in t_vals:
        u = (t ** exponent - t_lo ** exponent) / (t_hi ** exponent - t_lo ** exponent)
        out.append(round(lo + u * (hi - lo), 10))
    return out


def safe_write_config(path: Path, cfg: Dict[str, Any], force: bool = False) -> bool:
    """Write JSON config without silently clobbering existing differing configs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            existing = None
        if existing == cfg:
            print(f"[config] Unchanged -> {path}")
            return False
        if not force:
            print(
                f"[config] PRESERVED existing {path} (differs from new parameters; "
                f"pass --force to archive the old config and replace it)."
            )
            return False
        archive_dir = path.parent / "_archive"
        archive_dir.mkdir(parents=True, exist_ok=True)
        archived = archive_dir / f"{path.stem}_{_utc_stamp()}.json"
        shutil.copy2(path, archived)
        print(f"[config] Archived old config -> {archived}")

    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"[config] Wrote -> {path}")
    return True


def archive_existing_run_dir(run_dir: Path) -> Path | None:
    """Archive an existing run directory if it holds run_meta.json or .dat files."""
    if not run_dir.exists():
        return None
    has_data = (run_dir / "run_meta.json").exists() or any(run_dir.glob("*.dat"))
    if not has_data:
        return None
    archive_root = run_dir.parent / "_archive"
    archive_root.mkdir(parents=True, exist_ok=True)
    dst = archive_root / f"{run_dir.name}_{_utc_stamp()}"
    shutil.move(str(run_dir), str(dst))
    print(f"[protect] Archived previous run data -> {dst}")
    return dst


def cmd_gen_config(args: argparse.Namespace) -> int:
    betas = make_ladder(args.beta_max, args.beta_min, args.n_replicas, args.ladder)
    compile_params: Dict[str, Any] = {
        "dim": args.dim,
        "c_size": args.c_size,
        "n_replicas": args.n_replicas,
        "block_size": args.block_size,
        "moves_per_update": args.moves_per_update,
    }
    parameters: Dict[str, Any] = {
        "dim": args.dim,
        "c_size": args.c_size,
        "n_replicas": args.n_replicas,
        "moves_per_update": args.moves_per_update,
        "box_size": args.box_size,
    }

    A_val = make_step_As(betas, args.A, args.A_cold, args.A_hot, exponent=args.A_exponent)
    if isinstance(A_val, list):
        parameters["As"] = A_val
    else:
        parameters["A"] = A_val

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
        A2_val = make_step_As(betas2, args.A, args.A_cold, args.A_hot, exponent=args.A_exponent)
        if isinstance(A2_val, list):
            parameters["As_2"] = A2_val
        parameters["n_cycles"] = args.n_cycles
        parameters["n_measurements_1"] = args.n_measurements
        parameters["n_measurements_2"] = args.n_measurements_2 or args.n_measurements
        parameters["updates_per_measurement_1"] = args.updates_per_measurement
        parameters["updates_per_measurement_2"] = args.updates_per_measurement_2 or args.updates_per_measurement
        parameters["updates_equilibration"] = args.updates_equilibration

    if args.seed is not None:
        parameters["seed"] = args.seed

    cfg = {
        "model": "ljc_smart_mc",
        "algorithm": args.algo,
        "experiment": args.experiment,
        "data_format": {"delimiter": ";", "comment": "#"},
        "compile_params": compile_params,
        "parameters": parameters,
    }
    safe_write_config(Path(args.out), cfg, force=args.force)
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


def binary_spec(cfg: Dict[str, Any], profile: str, cxx: str) -> tuple[Path, List[str]]:
    algo = cfg["algorithm"]
    exp = cfg["experiment"]
    cp = dict(cfg["compile_params"])
    if algo == "full_ispt":
        cp["block_size"] = cp["n_replicas"]

    src_hash = compute_cpp_source_hash()
    key_obj = {
        "model": "ljc_smart_mc",
        "algorithm": algo,
        "experiment": exp,
        "compile_params": cp,
        "profile": profile,
        "cxx": cxx,
        "src_hash": src_hash,
    }
    short_hash = hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode("utf-8")).hexdigest()[:10]
    tag = (
        f"ljc_smart_mc_{algo}_{exp}_d{cp['dim']}_c{cp['c_size']}"
        f"_r{cp['n_replicas']}_b{cp['block_size']}_m{cp['moves_per_update']}"
    )
    bin_path = BUILD_BIN_DIR / f"{tag}_{profile}_{short_hash}"

    defines = [
        f'-DMC_CFG_ALGO_NAME="{algo}"',
        f"-DMC_CFG_DIM={cp['dim']}",
        f"-DMC_CFG_C_SIZE={cp['c_size']}",
        f"-DMC_CFG_N_REPLICAS={cp['n_replicas']}",
        f"-DMC_CFG_BLOCK_SIZE={cp['block_size']}",
        f"-DMC_CFG_MOVES_PER_UPDATE={cp['moves_per_update']}",
        "-DMC_EXP_RELAXATION" if exp == "relaxation" else "-DMC_EXP_EQUILIBRIUM",
    ]
    cmd = [
        cxx,
        "-std=c++23",
        "-Wall",
        "-Wextra",
        "-fopenmp",
        *profile_flags(profile),
        *defines,
        f"-I{CPP_DIR / 'include'}",
        str(CPP_DIR / "apps" / "runner_smart_mc_new.cpp"),
        str(CPP_DIR / "src" / "io" / "json_tools.cpp"),
        str(CPP_DIR / "src" / "io" / "data_reader.cpp"),
        "-o",
        str(bin_path),
    ]
    return bin_path, cmd


def parse_override_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def git_commit_short() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def cmd_run(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    for item in args.override:
        if "=" not in item:
            raise ValueError(f"Invalid --override '{item}'; expected key=value.")
        key, raw_val = item.split("=", 1)
        cfg["parameters"][key.strip()] = parse_override_value(raw_val.strip())

    cxx = args.cxx or shutil.which("g++") or "g++"
    bin_path, compile_cmd = binary_spec(cfg, args.profile, cxx)
    BUILD_BIN_DIR.mkdir(parents=True, exist_ok=True)

    cache_hit = bin_path.exists() and not args.force_rebuild
    compile_seconds = 0.0
    if not cache_hit:
        print(f"[build] Compiling specialized Smart MC binary -> {bin_path.name}")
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
    run_dir = Path(args.out).resolve() if args.out else (REPO_ROOT / "runs" / f"{cfg_path.stem}_{timestamp}")
    if not args.dry_run:
        archive_existing_run_dir(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
    meta_path = run_dir / "run_meta.json"

    tmp_cfg_path: Path | None = None
    exec_cfg_path = cfg_path
    if args.override:
        fd, tmp_name = tempfile.mkstemp(prefix="mc_smc_cfg_", suffix=".json")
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
    parser = argparse.ArgumentParser(description="LJC Smart MC (RDF 1978) meta-compiler & non-destructive runner.")
    sub = parser.add_subparsers(dest="command", required=True)

    gc = sub.add_parser("gen-config", help="Generate JSON config for ljc_smart_mc (non-destructive).")
    gc.add_argument("--out", required=True)
    gc.add_argument("--algo", choices=["pt", "pins", "pins_dual", "full_ispt"], default="pt")
    gc.add_argument("--experiment", choices=["equilibrium", "relaxation"], default="equilibrium")
    gc.add_argument("--dim", type=int, default=3)
    gc.add_argument("--c-size", type=int, default=38)
    gc.add_argument("--n-replicas", type=int, required=True)
    gc.add_argument("--block-size", type=int, default=4)
    gc.add_argument("--moves-per-update", type=int, default=1)
    gc.add_argument("--beta-max", type=float, required=True)
    gc.add_argument("--beta-min", type=float, required=True)
    gc.add_argument("--beta2-max", type=float, default=None)
    gc.add_argument("--beta2-min", type=float, default=None)
    gc.add_argument("--ladder", choices=["geometric", "linear", "uniform_t"], default="geometric")
    gc.add_argument("--box-size", type=float, default=2.65)
    gc.add_argument("--A", type=float, default=None, help="Scalar Brownian step A = D*dt (default: 2e-4).")
    gc.add_argument("--A-cold", type=float, default=None, help="Coldest-replica A (default: 1.5e-4 if scaled).")
    gc.add_argument("--A-hot", type=float, default=None, help="Hottest-replica A (default: 4.0e-4 if scaled).")
    gc.add_argument("--A-exponent", type=float, default=1.0, help="T^exponent scaling for per-replica As.")
    gc.add_argument("--swap-rate", type=float, default=0.5)
    gc.add_argument("--n-measurements", type=int, default=2000)
    gc.add_argument("--n-measurements-2", type=int, default=None)
    gc.add_argument("--updates-per-measurement", type=int, default=10)
    gc.add_argument("--updates-per-measurement-2", type=int, default=None)
    gc.add_argument("--n-cycles", type=int, default=100)
    gc.add_argument("--updates-equilibration", type=int, default=0)
    gc.add_argument("--seed", type=int, default=None)
    gc.add_argument("--force", action="store_true", help="Archive existing differing config and overwrite.")
    gc.set_defaults(func=cmd_gen_config)

    rn = sub.add_parser("run", help="Compile/cache and run ljc_smart_mc (archives any existing run data).")
    rn.add_argument("config")
    rn.add_argument("--out", default=None)
    rn.add_argument("--samples", type=int, default=1)
    rn.add_argument("--seed", type=int, default=None)
    rn.add_argument("--threads", type=int, default=None)
    rn.add_argument("--profile", choices=["release", "debug", "tsan"], default="release")
    rn.add_argument("--cxx", default=None)
    rn.add_argument("--override", action="append", default=[])
    rn.add_argument("--compile-only", action="store_true")
    rn.add_argument("--force-rebuild", action="store_true")
    rn.add_argument("--dry-run", action="store_true")
    rn.set_defaults(func=cmd_run)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
