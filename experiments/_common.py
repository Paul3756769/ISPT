"""Shared helpers for self-contained experiment folders."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List

EXPERIMENTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENTS_DIR.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
RUN_SCRIPT = SCRIPTS_DIR / "run_experiment.py"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_experiment import make_ladder, make_step_sizes  # noqa: E402, F401


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")[:19]


def write_config(path: Path, cfg: Dict[str, Any], *, force: bool = False) -> Path:
    """Write a JSON experiment config without silently overwriting existing differing files.

    If ``path`` already exists with different parameters:
      - When ``force=False`` (default), the existing file is preserved and a warning is printed.
      - When ``force=True``, the previous config is archived under ``<parent>/_archive/`` first.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            existing = None
        if existing == cfg:
            print(f"[setup] Unchanged {path}")
            return path
        if not force:
            print(
                f"[setup] PRESERVED existing {path} (differs from current setup; "
                f"pass force=True to archive the old config and replace it)."
            )
            return path
        archive_dir = path.parent / "_archive"
        archive_dir.mkdir(parents=True, exist_ok=True)
        archived = archive_dir / f"{path.stem}_{_utc_stamp()}.json"
        shutil.copy2(path, archived)
        print(f"[setup] Archived previous config -> {archived}")

    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"[setup] Wrote {path}")
    return path


def archive_existing_data(out_dir: Path) -> Path | None:
    """Archive an existing output directory if it already holds run_meta.json or .dat files."""
    if not out_dir.exists():
        return None
    has_data = (out_dir / "run_meta.json").exists() or any(out_dir.glob("*.dat"))
    if not has_data:
        return None
    archive_root = out_dir.parent / "_archive"
    archive_root.mkdir(parents=True, exist_ok=True)
    dst = archive_root / f"{out_dir.name}_{_utc_stamp()}"
    shutil.move(str(out_dir), str(dst))
    print(f"[protect] Archived previous run data -> {dst}")
    return dst


def build_base_config(
    *,
    model: str,
    algo: str,
    experiment: str,
    compile_params: Dict[str, Any],
    parameters: Dict[str, Any],
    delimiter: str = ";",
    comment: str = "#",
) -> Dict[str, Any]:
    """Assemble a canonical JSON config dict understood by scripts/run_experiment.py."""
    return {
        "model": model,
        "algorithm": algo,
        "experiment": experiment,
        "data_format": {"delimiter": delimiter, "comment": comment},
        "compile_params": compile_params,
        "parameters": parameters,
    }


def compile_and_run(
    config_path: Path,
    out_dir: Path,
    *,
    samples: int = 1,
    threads: int | None = None,
    seed: int | None = None,
    profile: str = "release",
    overrides: Iterable[str] = (),
    compile_only: bool = False,
    force_rebuild: bool = False,
) -> None:
    """Compile (or reuse cached) specialized C++23 executable and run it."""
    cmd: List[str] = [
        sys.executable,
        str(RUN_SCRIPT),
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

    if not compile_only:
        archive_existing_data(out_dir)

    subprocess.run(cmd, check=True)


def execute_notebook(nb_path: Path) -> None:
    """Execute a Jupyter notebook in-place so outputs and inline plots are refreshed."""
    cmd = [
        sys.executable,
        "-m",
        "nbconvert",
        "--to",
        "notebook",
        "--execute",
        "--inplace",
        str(nb_path),
    ]
    subprocess.run(cmd, check=True)


def add_common_run_args(parser) -> None:
    """Add standard CLI flags shared across experiment run.py scripts."""
    parser.add_argument("--quick", action="store_true", help="Short smoke-test overrides for fast verification.")
    parser.add_argument("--samples", type=int, default=1, help="Number of independent sample runs per config.")
    parser.add_argument("--threads", type=int, default=None, help="OMP_NUM_THREADS override.")
    parser.add_argument("--seed", type=int, default=None, help="Override master RNG seed.")
    parser.add_argument("--profile", choices=["release", "debug", "tsan"], default="release")
    parser.add_argument("--compile-only", action="store_true", help="Compile/cache binaries without running.")
    parser.add_argument("--force-rebuild", action="store_true", help="Ignore binary cache and recompile.")
    parser.add_argument("--analyze", action="store_true", help="Execute analysis.ipynb in-place after simulation.")
