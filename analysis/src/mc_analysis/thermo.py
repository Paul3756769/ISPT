"""Thermodynamic observables and energy-histogram overlap."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from mc_analysis.diagnostics import (
    blocking_analysis,
    effective_sample_size,
    integrated_autocorrelation_time,
)
from mc_analysis.io import SimulationRun


def histogram_overlap(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    n_bins: int = 80,
) -> float:
    """Compute the overlap coefficient integral min(p_A(E), p_B(E)) dE in [0, 1]."""
    a = np.asarray(samples_a, dtype=float)
    b = np.asarray(samples_b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return 0.0
    lo = min(float(a.min()), float(b.min()))
    hi = max(float(a.max()), float(b.max()))
    if lo == hi:
        return 1.0
    edges = np.linspace(lo, hi, n_bins + 1)
    pa, _ = np.histogram(a, bins=edges, density=True)
    pb, _ = np.histogram(b, bins=edges, density=True)
    dx = edges[1] - edges[0]
    return float(np.sum(np.minimum(pa, pb)) * dx)


def compute_thermodynamics(
    run: SimulationRun,
    burn_in: float = 0.2,
    compute_tau: bool = True,
) -> pd.DataFrame:
    """Compute per-temperature thermodynamic summary statistics with correlated errors."""
    df = run.combined(burn_in=burn_in)
    rows = []

    for slot, beta in enumerate(run.betas):
        e_col = f"E_{slot}"
        if e_col not in df.columns:
            continue
        e = df[e_col].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        if e.size == 0:
            continue

        _, _, e_err_block = blocking_analysis(e)
        tau_int = integrated_autocorrelation_time(e) if compute_tau and e.size >= 16 else float("nan")
        ess = effective_sample_size(e, tau_int=tau_int) if np.isfinite(tau_int) else float("nan")
        ess_per_sec = (
            ess / run.wall_seconds
            if (np.isfinite(ess) and run.wall_seconds and run.wall_seconds > 0.0)
            else float("nan")
        )

        rec = {
            "run": run.name,
            "model": run.model,
            "algorithm": run.algorithm,
            "slot": slot,
            "beta": beta,
            "kT": 1.0 / beta if beta > 0 else float("nan"),
            "n_samples": int(e.size),
            "E_mean": float(np.mean(e)),
            "E_err": float(e_err_block),
            "E_std": float(np.std(e, ddof=1)) if e.size > 1 else 0.0,
            "E_min": float(np.min(e)),
            "Cv": float((beta ** 2) * np.var(e, ddof=1)) if e.size > 1 else 0.0,
            "tau_int": float(tau_int),
            "ESS": float(ess),
            "ESS_per_s": float(ess_per_sec),
        }

        gyr_col = f"gyration_{slot}"
        if gyr_col in df.columns:
            rg = df[gyr_col].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
            rec["Rg_mean"] = float(np.mean(rg)) if rg.size else float("nan")

        ord_col = f"order_param_{slot}"
        if ord_col in df.columns:
            op = df[ord_col].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
            rec["order_param_mean"] = float(np.mean(op)) if op.size else float("nan")

        rows.append(rec)

    return pd.DataFrame(rows)


def adjacent_overlaps(
    run: SimulationRun,
    burn_in: float = 0.2,
    n_bins: int = 80,
) -> List[Tuple[int, int, float]]:
    """Compute energy-histogram overlap coefficients for all neighboring temperature slots."""
    df = run.combined(burn_in=burn_in)
    overlaps: List[Tuple[int, int, float]] = []
    for i in range(run.n_replicas - 1):
        ca, cb = f"E_{i}", f"E_{i + 1}"
        if ca in df.columns and cb in df.columns:
            ov = histogram_overlap(df[ca].to_numpy(), df[cb].to_numpy(), n_bins=n_bins)
            overlaps.append((i, i + 1, ov))
    return overlaps
