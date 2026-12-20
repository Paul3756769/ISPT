"""Theoretical reference minima loader for Lennard-Jones clusters (e.g., Wales CCD)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


@dataclass
class ClusterMinimum:
    """Single stationary-point geometry with calculated energy and gyration radius."""

    rank: int
    name: str
    n_atoms: int
    positions: np.ndarray
    e_lj: float
    e_box: float
    e_tot: float
    rg: float
    max_r: float


def lj_energy_and_rg(
    positions: np.ndarray,
    box_size: float | None = 2.65,
) -> Dict[str, float]:
    """Compute exact LJ energy, confining box potential, and gyration radius in sigma units.

    Matches the C++ definition in ``cpp/include/sim/potentials.hpp``:
      - ``E_lj  = sum_{i<j} 4 * (r_ij^-12 - r_ij^-6)``
      - ``E_box = sum_i (|r_i - r_cm|^2 / box_size^2)^10``
      - ``Rg    = sqrt(mean_i |r_i - r_cm|^2)``
    """
    coords = np.asarray(positions, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) coordinates, got shape {coords.shape}.")
    n = coords.shape[0]
    if n < 2:
        raise ValueError("Need at least 2 atoms to compute Lennard-Jones energy.")

    center = np.mean(coords, axis=0)
    centered = coords - center
    r_cm_sq = np.sum(centered ** 2, axis=1)
    rg = float(np.sqrt(np.mean(r_cm_sq)))
    max_r = float(np.sqrt(np.max(r_cm_sq)))

    diff = centered[:, None, :] - centered[None, :, :]
    r_sq = np.sum(diff ** 2, axis=-1)
    iu = np.triu_indices(n, k=1)
    r_sq_pairs = r_sq[iu]
    if np.any(r_sq_pairs <= 0.0):
        raise ValueError("Overlapping atoms detected (r_ij == 0).")
    inv_r2 = 1.0 / r_sq_pairs
    inv_r6 = inv_r2 ** 3
    e_lj = float(np.sum(4.0 * (inv_r6 ** 2 - inv_r6)))

    if box_size is not None and box_size > 0.0:
        scaled = r_cm_sq / (float(box_size) ** 2)
        e_box = float(np.sum(scaled ** 10))
    else:
        e_box = 0.0

    return {
        "E_lj": e_lj,
        "E_box": e_box,
        "E_tot": e_lj + e_box,
        "Rg": rg,
        "max_r": max_r,
    }


def _parse_coord_tokens(line: str) -> List[float] | None:
    """Extract (x, y, z) floats from either 'x y z' or 'SYM x y z' lines."""
    parts = line.split()
    if len(parts) == 3:
        try:
            return [float(parts[0]), float(parts[1]), float(parts[2])]
        except ValueError:
            return None
    if len(parts) == 4:
        try:
            return [float(parts[1]), float(parts[2]), float(parts[3])]
        except ValueError:
            return None
    return None


def load_cluster_minima(
    path: str | Path,
    c_size: int = 38,
    box_size: float | None = 2.65,
) -> pd.DataFrame:
    """Load one or more LJ cluster minima from a formatted coordinate file.

    Supported layouts (coordinates in reduced Lennard-Jones ``sigma`` units):
      1. Concatenated blocks of ``c_size`` whitespace-delimited ``x y z`` lines
         (optionally separated by blank lines and/or ``# name: <label>`` comments).
      2. Standard ``.xyz`` blocks (atom count line, comment line, then ``c_size``
         lines of ``[element] x y z``).

    Returns a DataFrame sorted by ``E_lj`` ascending with columns
    ``[rank, name, n_atoms, E_lj, E_box, E_tot, Rg, max_r]``.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Minima file not found: {file_path}")

    raw_lines = file_path.read_text(encoding="utf-8").splitlines()
    blocks: List[tuple[str, np.ndarray]] = []
    cur_coords: List[List[float]] = []
    pending_name: str | None = None
    skip_xyz_comment = False

    def flush_block() -> None:
        nonlocal cur_coords, pending_name
        if not cur_coords:
            return
        if len(cur_coords) != c_size:
            raise ValueError(
                f"Expected {c_size} atoms in minimum block '{pending_name or len(blocks) + 1}', "
                f"got {len(cur_coords)}."
            )
        label = pending_name or f"min_{len(blocks) + 1}"
        blocks.append((label, np.asarray(cur_coords, dtype=float)))
        cur_coords = []
        pending_name = None

    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            flush_block()
            continue
        if skip_xyz_comment:
            if not pending_name:
                pending_name = stripped.lstrip("#").strip() or None
            skip_xyz_comment = False
            continue
        if stripped.startswith("#"):
            comment_body = stripped.lstrip("#").strip()
            low = comment_body.lower()
            if low.startswith("name:"):
                flush_block()
                pending_name = comment_body.split(":", 1)[1].strip() or None
            continue
        # Detect standard XYZ header count line when starting a new block
        if not cur_coords and stripped.isdigit() and int(stripped) == c_size:
            skip_xyz_comment = True
            continue
        triple = _parse_coord_tokens(stripped)
        if triple is None:
            continue
        cur_coords.append(triple)
        if len(cur_coords) == c_size:
            flush_block()

    flush_block()
    if not blocks:
        raise ValueError(f"No valid {c_size}-atom minima found in {file_path}.")

    rows = []
    for idx, (label, coords) in enumerate(blocks, start=1):
        obs = lj_energy_and_rg(coords, box_size=box_size)
        rows.append({
            "rank": idx,
            "name": label,
            "n_atoms": int(coords.shape[0]),
            "E_lj": obs["E_lj"],
            "E_box": obs["E_box"],
            "E_tot": obs["E_tot"],
            "Rg": obs["Rg"],
            "max_r": obs["max_r"],
        })

    df = pd.DataFrame(rows).sort_values("E_lj", ascending=True).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df
