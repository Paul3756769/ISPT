"""MCMC error estimation and autocorrelation diagnostics."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.signal import fftconvolve


def binning(ts: np.ndarray, n_bins: int) -> np.ndarray:
    """Chunk time series into n_bins equal bins and return the mean of each bin."""
    arr = np.asarray(ts, dtype=float)
    if arr.size < n_bins or n_bins < 1:
        raise ValueError(f"Time series length ({arr.size}) must be >= n_bins ({n_bins}).")
    bin_size = arr.size // n_bins
    return arr[: bin_size * n_bins].reshape(n_bins, bin_size).mean(axis=1)


def blocking_analysis(ts: np.ndarray, min_blocks: int = 16) -> Tuple[np.ndarray, np.ndarray, float]:
    """Flyvbjerg-Petersen iterative blocking error analysis.

    Returns:
        block_sizes: array of block sizes (powers of 2)
        errors: standard error estimate at each blocking level
        plateau_error: conservative error estimate (max over reliable levels)
    """
    x = np.asarray(ts, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 4:
        return np.array([1]), np.array([float("nan")]), float("nan")

    block_sizes = []
    errors = []
    cur = x.copy()
    bs = 1

    while cur.size >= max(min_blocks, 4):
        err = float(np.std(cur, ddof=1) / np.sqrt(cur.size))
        block_sizes.append(bs)
        errors.append(err)
        if cur.size < 2 * max(min_blocks, 4):
            break
        n_pairs = cur.size // 2
        cur = 0.5 * (cur[: 2 * n_pairs : 2] + cur[1 : 2 * n_pairs : 2])
        bs *= 2

    sizes_arr = np.asarray(block_sizes, dtype=int)
    errs_arr = np.asarray(errors, dtype=float)
    plateau_error = float(np.max(errs_arr)) if errs_arr.size else float("nan")
    return sizes_arr, errs_arr, plateau_error


def autocorrelation_fft(ts: np.ndarray) -> np.ndarray:
    """Normalized autocorrelation function rho(k) computed via FFT."""
    x = np.asarray(ts, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 2:
        return np.array([1.0])
    centered = x - np.mean(x)
    var = float(np.dot(centered, centered))
    if var == 0.0:
        out = np.zeros(n)
        out[0] = 1.0
        return out
    corr = fftconvolve(centered, centered[::-1], mode="full")[n - 1 :]
    return corr / var


def integrated_autocorrelation_time(ts: np.ndarray, c: float = 5.0) -> float:
    """Estimate integrated autocorrelation time tau_int using Sokal's windowing rule.

    Uses the convention tau_int = 1 + 2 * sum_{k=1}^{W} rho(k) so white noise has
    tau_int ~= 1 and AR(1) with coefficient phi has tau_int ~= (1 + phi) / (1 - phi).
    """
    rho = autocorrelation_fft(ts)
    n = rho.size
    if n < 4:
        return 1.0
    tau = 1.0
    for w in range(1, n // 2):
        tau += 2.0 * float(rho[w])
        if w >= c * tau:
            break
    return max(1.0, float(tau))


def effective_sample_size(ts: np.ndarray, tau_int: float | None = None) -> float:
    """Effective sample size N_eff = N / tau_int."""
    x = np.asarray(ts, dtype=float)
    n = int(np.sum(np.isfinite(x)))
    if n == 0:
        return 0.0
    tau = integrated_autocorrelation_time(x) if tau_int is None else float(tau_int)
    return float(n / max(tau, 1.0))


def block_bootstrap(
    ts: np.ndarray,
    stat_fn=np.mean,
    block_size: int = 16,
    n_resamples: int = 500,
    seed: int = 0,
) -> Tuple[float, float]:
    """Non-overlapping circular block bootstrap returning (point_estimate, std_error)."""
    x = np.asarray(ts, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n == 0:
        return float("nan"), float("nan")
    bs = max(1, min(block_size, n))
    n_blocks = int(np.ceil(n / bs))
    rng = np.random.default_rng(seed)

    point = float(stat_fn(x))
    boot = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + np.arange(bs)[None, :]).ravel()[:n] % n
        boot[b] = float(stat_fn(x[idx]))
    return point, float(np.std(boot, ddof=1))
