"""Periodic relaxation-experiment analysis (matching thesis Sec. 3.2.2)."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.integrate import simpson
from scipy.stats import ttest_ind


def periodic_wrap(ts: np.ndarray, period: int) -> np.ndarray:
    """Reshape a 1D periodic time series into (n_periods, period), dropping any partial tail."""
    arr = np.asarray(ts, dtype=float)
    if arr.size < period or period < 1:
        raise ValueError(f"Time series length ({arr.size}) must be >= period ({period}).")
    n_periods = arr.size // period
    return arr[: n_periods * period].reshape(n_periods, period)


def periodic_mean_std_err(ts: np.ndarray, period: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (mean, std, std_err) over all periods at each step inside one period."""
    wrapped = periodic_wrap(ts, period)
    n_periods = wrapped.shape[0]
    means = np.mean(wrapped, axis=0)
    stds = np.std(wrapped, axis=0, ddof=1) if n_periods > 1 else np.zeros(period)
    errs = stds / np.sqrt(n_periods)
    return means, stds, errs


def cooling_integrals(
    ts: np.ndarray,
    period: int,
    cooling_length: int,
    eq_reference: float,
    dx: float = 1.0,
) -> np.ndarray:
    """Integrate (O(t) - eq_reference) over each cooling segment using Simpson's 1/3 rule."""
    if cooling_length > period:
        raise ValueError("cooling_length must be <= period.")
    wrapped = periodic_wrap(ts, period)[:, :cooling_length] - float(eq_reference)
    return np.asarray(simpson(wrapped, dx=dx, axis=1), dtype=float)


def compare_relaxation_welch(
    integrals_a: np.ndarray,
    integrals_b: np.ndarray,
) -> Dict[str, float]:
    """Two-sample Welch t-test comparing per-period integrated relaxation curves."""
    a = np.asarray(integrals_a, dtype=float)
    b = np.asarray(integrals_b, dtype=float)
    res = ttest_ind(a, b, equal_var=False)
    return {
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "diff_a_minus_b": float(np.mean(a) - np.mean(b)),
        "t_stat": float(res.statistic),
        "p_value": float(res.pvalue),
        "n_a": int(a.size),
        "n_b": int(b.size),
    }
