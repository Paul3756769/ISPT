"""Run manifest and time-series loaders (new run_meta.json dirs & legacy configs)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


@dataclass
class SimulationRun:
    """Loaded replica-exchange simulation run (possibly with multiple sample trajectories)."""

    name: str
    run_dir: Path
    model: str
    algorithm: str
    experiment: str
    betas: List[float]
    dataframes: List[pd.DataFrame]
    metadata: Dict[str, Any] = field(default_factory=dict)
    betas_2: List[float] | None = None
    step_sizes: List[float] | None = None
    wall_seconds: float | None = None
    max_energy_drift: float | None = None

    @property
    def n_replicas(self) -> int:
        return len(self.betas)

    @property
    def n_samples(self) -> int:
        return len(self.dataframes)

    def combined(self, burn_in: float = 0.0) -> pd.DataFrame:
        """Concatenate post-burn-in trajectories across all samples."""
        chunks = [slice_burn_in(df, burn_in) for df in self.dataframes]
        return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def slice_burn_in(df: pd.DataFrame, burn_in: float | int) -> pd.DataFrame:
    """Discard initial burn-in rows (fractional if 0 <= burn_in < 1, else integer count)."""
    if burn_in == 0:
        return df
    if isinstance(burn_in, float) and 0.0 < burn_in < 1.0:
        idx = int(len(df) * burn_in)
    else:
        idx = int(burn_in)
    return df.iloc[idx:].reset_index(drop=True)


def _load_dat_file(path: Path, delimiter: str = ";", comment: str = "#") -> pd.DataFrame:
    return pd.read_csv(path, sep=delimiter, comment=comment)


def _find_legacy_dat_files(data_dir: Path, stem: str) -> List[Path]:
    pattern = re.compile(rf"^{re.escape(stem)}(?:_\d+)*\.dat$")
    return sorted(p for p in data_dir.iterdir() if p.is_file() and pattern.match(p.name))


def load_run(path: str | Path, data_dir: str | Path | None = None) -> SimulationRun:
    """Load a run directory containing run_meta.json, or a legacy JSON config + data dir."""
    target = Path(path).resolve()

    if target.is_dir():
        meta_path = target / "run_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"No run_meta.json found in {target}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cfg = meta.get("config", {})
        params = cfg.get("parameters", {})
        fmt = cfg.get("data_format", {})
        delim = fmt.get("delimiter", ";")
        comment = fmt.get("comment", "#")

        sample_entries = meta.get("samples", [])
        dfs: List[pd.DataFrame] = []
        for entry in sample_entries:
            fp = Path(entry["filepath"])
            if not fp.exists():
                fp = target / fp.name
            dfs.append(_load_dat_file(fp, delim, comment))

        betas = list(params.get("betas") or params.get("betas_1") or [])
        betas_2 = list(params["betas_2"]) if "betas_2" in params else None
        step_sizes = params.get("step_sizes")
        if step_sizes is None and "step_size" in params:
            step_sizes = [float(params["step_size"])] * len(betas)

        return SimulationRun(
            name=target.name,
            run_dir=target,
            model=meta.get("model", cfg.get("model", "ljc")),
            algorithm=meta.get("algorithm", cfg.get("algorithm", "unknown")),
            experiment=meta.get("experiment", cfg.get("experiment", "equilibrium")),
            betas=[float(b) for b in betas],
            betas_2=[float(b) for b in betas_2] if betas_2 is not None else None,
            step_sizes=[float(s) for s in step_sizes] if step_sizes is not None else None,
            dataframes=dfs,
            metadata=meta,
            wall_seconds=meta.get("total_wall_seconds"),
            max_energy_drift=meta.get("max_energy_drift"),
        )

    # Legacy JSON config file path
    if target.suffix == ".json" and target.is_file():
        cfg = json.loads(target.read_text(encoding="utf-8"))
        params = cfg.get("parameters", {})
        fmt = cfg.get("data_format", {})
        delim = fmt.get("delimiter", ";")
        comment = fmt.get("comment", "#")
        search_dir = Path(data_dir).resolve() if data_dir else target.parent
        dat_files = _find_legacy_dat_files(search_dir, target.stem)
        if not dat_files:
            raise FileNotFoundError(f"No matching .dat files for {target.stem} in {search_dir}")
        dfs = [_load_dat_file(p, delim, comment) for p in dat_files]
        betas = list(params.get("betas") or params.get("betas_1") or [])
        betas_2 = list(params["betas_2"]) if "betas_2" in params else None
        return SimulationRun(
            name=target.stem,
            run_dir=search_dir,
            model=cfg.get("model", "ljc"),
            algorithm=cfg.get("algorithm", "legacy"),
            experiment=cfg.get("experiment", "relaxation" if betas_2 else "equilibrium"),
            betas=[float(b) for b in betas],
            betas_2=[float(b) for b in betas_2] if betas_2 is not None else None,
            dataframes=dfs,
            metadata=cfg,
        )

    raise ValueError(f"Cannot load simulation run from: {target}")
