"""Log-space 1D WHAM solver and 2D phase-space histogram reweighting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from mc_analysis.io import SimulationRun, slice_burn_in


@dataclass
class WHAMResult:
    """Result of solving the 1D log-space WHAM self-consistent equations."""

    betas: np.ndarray
    f_k: np.ndarray
    e_ref: float
    e_bin_centers: np.ndarray
    log_dos: np.ndarray
    n_k: np.ndarray
    n_iter: int
    max_delta: float
    converged: bool


def solve_wham_1d(
    energies_by_beta: Sequence[np.ndarray],
    betas: Sequence[float],
    n_bins: int = 250,
    tol: float = 1e-10,
    max_iter: int = 10000,
) -> WHAMResult:
    """Solve the self-consistent WHAM equations in log space.

    Energies are shifted by the pooled mean energy ``e_ref`` to avoid overflow
    at low temperatures (large ``beta * |E|``).
    """
    betas_arr = np.asarray(betas, dtype=float)
    k_count = len(betas_arr)
    if len(energies_by_beta) != k_count:
        raise ValueError("energies_by_beta and betas must have the same length.")

    cleaned: List[np.ndarray] = []
    n_k = np.zeros(k_count, dtype=float)
    for k, arr in enumerate(energies_by_beta):
        e = np.asarray(arr, dtype=float)
        e = e[np.isfinite(e)]
        cleaned.append(e)
        n_k[k] = float(e.size)

    if np.any(n_k == 0):
        non_empty = n_k > 0
        if not np.any(non_empty):
            raise ValueError("All energy arrays are empty.")
    all_e = np.concatenate([e for e in cleaned if e.size > 0])
    e_ref = float(np.mean(all_e))
    e_lo = float(np.min(all_e))
    e_hi = float(np.max(all_e))
    if e_lo == e_hi:
        e_lo -= 0.5
        e_hi += 0.5
    else:
        pad = 1e-9 * (e_hi - e_lo)
        e_lo -= pad
        e_hi += pad

    edges = np.linspace(e_lo, e_hi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    h_tot = np.zeros(n_bins, dtype=float)
    for e in cleaned:
        if e.size > 0:
            h_tot += np.histogram(e, bins=edges)[0]

    active = h_tot > 0
    log_h = np.log(h_tot[active])
    dE = centers[active] - e_ref

    valid_k = n_k > 0
    log_nk = np.where(valid_k, np.log(np.maximum(n_k, 1.0)), -np.inf)
    beta_dE = betas_arr[:, None] * dE[None, :]  # (K, B_active)

    f_k = np.zeros(k_count, dtype=float)
    log_dos_active = np.zeros(int(np.sum(active)), dtype=float)
    converged = False
    max_delta = float("inf")
    n_iter = 0

    for it in range(1, max_iter + 1):
        n_iter = it
        # log_denom_b = logsumexp_k(ln N_k + f_k - beta_k * dE_b)
        log_denom = logsumexp((log_nk + f_k)[:, None] - beta_dE, axis=0)
        log_dos_active = log_h - log_denom
        f_new = -logsumexp(log_dos_active[None, :] - beta_dE, axis=1)
        f_new = np.where(valid_k, f_new, 0.0)
        first_valid = int(np.argmax(valid_k))
        f_new -= f_new[first_valid]
        max_delta = float(np.max(np.abs(f_new[valid_k] - f_k[valid_k])))
        f_k = f_new
        if max_delta < tol:
            converged = True
            break

    log_dos = np.full(n_bins, -np.inf, dtype=float)
    log_dos[active] = log_dos_active

    return WHAMResult(
        betas=betas_arr,
        f_k=f_k,
        e_ref=e_ref,
        e_bin_centers=centers,
        log_dos=log_dos,
        n_k=n_k,
        n_iter=n_iter,
        max_delta=max_delta,
        converged=converged,
    )


def wham_thermodynamics(wham_res: WHAMResult, target_betas: Sequence[float]) -> pd.DataFrame:
    """Compute continuous WHAM <E>, Cv, and log Z(beta) on an arbitrary beta grid."""
    active = np.isfinite(wham_res.log_dos)
    log_dos = wham_res.log_dos[active]
    e_vals = wham_res.e_bin_centers[active]
    dE = e_vals - wham_res.e_ref

    rows = []
    for beta in target_betas:
        b = float(beta)
        log_w = log_dos - b * dE
        log_z = float(logsumexp(log_w))
        p = np.exp(log_w - log_z)
        e_mean = float(np.sum(p * e_vals))
        e_var = float(np.sum(p * (e_vals - e_mean) ** 2))
        rows.append({
            "beta": b,
            "kT": 1.0 / b if b > 0 else float("nan"),
            "E_mean": e_mean,
            "Cv": float((b ** 2) * e_var),
            "log_Z": log_z,
        })
    return pd.DataFrame(rows)


def wham_sample_log_denom(
    energies: np.ndarray,
    betas: np.ndarray,
    f_k: np.ndarray,
    n_k: np.ndarray,
    e_ref: float,
    chunk_size: int = 50000,
) -> np.ndarray:
    """Compute logsumexp_k(ln N_k + f_k - beta_k * (E_n - e_ref)) in bounded memory."""
    e = np.asarray(energies, dtype=float)
    b = np.asarray(betas, dtype=float)
    f = np.asarray(f_k, dtype=float)
    nk = np.asarray(n_k, dtype=float)
    valid_k = nk > 0
    coeff = (np.log(nk[valid_k]) + f[valid_k])[:, None]
    b_valid = b[valid_k][:, None]

    out = np.empty(e.shape[0], dtype=float)
    for start in range(0, e.shape[0], chunk_size):
        end = min(start + chunk_size, e.shape[0])
        dE = e[start:end] - e_ref
        out[start:end] = logsumexp(coeff - b_valid * dE[None, :], axis=0)
    return out


def wham_sample_weights(
    energies: np.ndarray,
    betas: np.ndarray,
    f_k: np.ndarray,
    n_k: np.ndarray,
    target_beta: float,
    e_ref: float = 0.0,
    log_denom: np.ndarray | None = None,
) -> np.ndarray:
    """Return normalized MBAR/WHAM sample weights summing to 1 at target_beta."""
    e = np.asarray(energies, dtype=float)
    if log_denom is None:
        log_denom = wham_sample_log_denom(e, betas, f_k, n_k, e_ref)
    log_w = -float(target_beta) * (e - e_ref) - log_denom
    log_w -= float(logsumexp(log_w))
    return np.exp(log_w)


def wham_reweighted_histogram_2d(
    energies: np.ndarray,
    obs: np.ndarray,
    betas: Sequence[float],
    wham_res: WHAMResult,
    target_beta: float,
    e_edges: np.ndarray,
    y_edges: np.ndarray,
    log_denom: np.ndarray | None = None,
) -> np.ndarray:
    """Accumulate a normalized 2D (E, obs) probability histogram at target_beta."""
    e = np.asarray(energies, dtype=float)
    y = np.asarray(obs, dtype=float)
    b = np.asarray(betas, dtype=float)
    w = wham_sample_weights(
        e, b, wham_res.f_k, wham_res.n_k, target_beta, e_ref=wham_res.e_ref, log_denom=log_denom
    )
    h, _, _ = np.histogram2d(e, y, bins=[e_edges, y_edges], weights=w)
    total = float(h.sum())
    if total > 0.0:
        h = h / total
    return h


def wham_ladder_averaged_histogram_2d(
    energies: np.ndarray,
    obs: np.ndarray,
    betas: Sequence[float],
    wham_res: WHAMResult,
    e_edges: np.ndarray,
    y_edges: np.ndarray,
    log_denom: np.ndarray | None = None,
) -> np.ndarray:
    """Accumulate the ladder-averaged WHAM 2D (E, obs) probability histogram.

    Computes P_bar(E, y) = (1/K) sum_k P(E, y | beta_k) using precomputed
    log_denom so only a single 2D histogram pass is needed.
    """
    e = np.asarray(energies, dtype=float)
    y = np.asarray(obs, dtype=float)
    b = np.asarray(betas, dtype=float)
    if log_denom is None:
        log_denom = wham_sample_log_denom(e, b, wham_res.f_k, wham_res.n_k, wham_res.e_ref)

    w_avg = np.zeros(e.shape[0], dtype=float)
    inv_k = 1.0 / float(len(b))
    for beta_k in b:
        w_avg += inv_k * wham_sample_weights(
            e, b, wham_res.f_k, wham_res.n_k, float(beta_k), e_ref=wham_res.e_ref, log_denom=log_denom
        )

    h, _, _ = np.histogram2d(e, y, bins=[e_edges, y_edges], weights=w_avg)
    total = float(h.sum())
    if total > 0.0:
        h = h / total
    return h


def shared_phase_space_edges(
    runs: Sequence[SimulationRun],
    y_col_prefix: str = "gyration",
    burn_in: float = 0.2,
    n_bins_e: int = 28,
    n_bins_y: int = 28,
    clip_percentiles: Tuple[float, float] = (0.1, 99.9),
    slots: Sequence[int] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute shared regional 2D (E, obs) histogram bin edges across all runs.

    When ``slots`` is provided, only those temperature slot indices are pooled
    to produce focused bin edges around a specific temperature regime.
    """
    e_chunks: List[np.ndarray] = []
    y_chunks: List[np.ndarray] = []
    for run in runs:
        if slots is None:
            slot_indices = list(range(run.n_replicas))
        else:
            slot_indices = [s for s in slots if 0 <= s < run.n_replicas]
        for df_raw in run.dataframes:
            df = slice_burn_in(df_raw, burn_in)
            for s in slot_indices:
                ec = f"E_{s}"
                yc = f"{y_col_prefix}_{s}"
                if ec not in df.columns or yc not in df.columns:
                    continue
                ev = df[ec].to_numpy(dtype=float)
                yv = df[yc].to_numpy(dtype=float)
                mask = np.isfinite(ev) & np.isfinite(yv)
                if np.any(mask):
                    e_chunks.append(ev[mask])
                    y_chunks.append(yv[mask])
    if not e_chunks:
        raise ValueError(f"No valid (E_i, {y_col_prefix}_i) samples found across runs.")

    all_e = np.concatenate(e_chunks)
    all_y = np.concatenate(y_chunks)
    e_lo, e_hi = np.percentile(all_e, clip_percentiles)
    y_lo, y_hi = np.percentile(all_y, clip_percentiles)
    if e_lo == e_hi:
        e_lo, e_hi = e_lo - 0.5, e_hi + 0.5
    if y_lo == y_hi:
        y_lo, y_hi = y_lo - 0.5, y_hi + 0.5
    return np.linspace(e_lo, e_hi, n_bins_e + 1), np.linspace(y_lo, y_hi, n_bins_y + 1)


def compute_per_run_wham(
    run: SimulationRun,
    e_edges: np.ndarray,
    y_edges: np.ndarray,
    target_beta: float | None = None,
    y_col_prefix: str = "gyration",
    burn_in: float = 0.2,
    n_wham_bins: int = 250,
    tol: float = 1e-10,
    max_iter: int = 10000,
    extra_targets: Dict[str, Tuple[float, np.ndarray, np.ndarray]] | None = None,
) -> Dict[str, object]:
    """Solve WHAM and compute normalized 2D phase-space histograms for each sample run.

    ``extra_targets`` optionally maps ``label -> (beta_star, e_edges_t, y_edges_t)``
    so multiple target temperatures (each with focused bin edges) are reweighted
    in one pass from the same WHAM solution and precomputed ``log_denom``.
    """
    betas = np.asarray(run.betas, dtype=float)
    n_e = len(e_edges) - 1
    n_y = len(y_edges) - 1
    n_samples = len(run.dataframes)

    hist_ladder = np.zeros((n_samples, n_e, n_y), dtype=float)
    hist_target = np.zeros((n_samples, n_e, n_y), dtype=float) if target_beta is not None else None
    hist_targets: Dict[str, np.ndarray] = {}
    if extra_targets:
        for t_name, (_, te_edges, ty_edges) in extra_targets.items():
            hist_targets[t_name] = np.zeros(
                (n_samples, len(te_edges) - 1, len(ty_edges) - 1), dtype=float
            )
    wham_results: List[WHAMResult] = []
    stat_rows: List[Dict[str, object]] = []
    meta_samples = run.metadata.get("samples", []) if isinstance(run.metadata, dict) else []

    mid_slot = run.n_replicas // 2
    hot_slot = run.n_replicas - 1

    for s_idx, df_raw in enumerate(run.dataframes):
        df = slice_burn_in(df_raw, burn_in)
        energies_by_beta: List[np.ndarray] = []
        obs_by_beta: List[np.ndarray] = []
        for slot in range(run.n_replicas):
            ec = f"E_{slot}"
            yc = f"{y_col_prefix}_{slot}"
            ev = df[ec].to_numpy(dtype=float) if ec in df.columns else np.array([], dtype=float)
            yv = df[yc].to_numpy(dtype=float) if yc in df.columns else np.full_like(ev, np.nan)
            mask = np.isfinite(ev) & np.isfinite(yv)
            energies_by_beta.append(ev[mask])
            obs_by_beta.append(yv[mask])

        wres = solve_wham_1d(energies_by_beta, betas, n_bins=n_wham_bins, tol=tol, max_iter=max_iter)
        wham_results.append(wres)

        all_e = np.concatenate([e for e in energies_by_beta if e.size > 0])
        all_y = np.concatenate([y for y in obs_by_beta if y.size > 0])
        log_denom = wham_sample_log_denom(all_e, betas, wres.f_k, wres.n_k, wres.e_ref)

        hist_ladder[s_idx] = wham_ladder_averaged_histogram_2d(
            all_e, all_y, betas, wres, e_edges, y_edges, log_denom=log_denom
        )
        if hist_target is not None and target_beta is not None:
            hist_target[s_idx] = wham_reweighted_histogram_2d(
                all_e, all_y, betas, wres, target_beta, e_edges, y_edges, log_denom=log_denom
            )
        if extra_targets:
            for t_name, (t_beta, te_edges, ty_edges) in extra_targets.items():
                hist_targets[t_name][s_idx] = wham_reweighted_histogram_2d(
                    all_e, all_y, betas, wres, t_beta, te_edges, ty_edges, log_denom=log_denom
                )

        rtc_cols = [f"rtc_{i}" for i in range(run.n_replicas) if f"rtc_{i}" in df_raw.columns]
        total_rt = float(sum(df_raw.iloc[-1][c] for c in rtc_cols)) if (rtc_cols and not df_raw.empty) else float("nan")
        s_meta = meta_samples[s_idx] if s_idx < len(meta_samples) else {}

        e0 = energies_by_beta[0]
        em = energies_by_beta[mid_slot]
        eh = energies_by_beta[hot_slot]
        y0 = obs_by_beta[0]
        row: Dict[str, object] = {
            "run": run.name,
            "algorithm": run.algorithm,
            "sample": s_idx,
            "E_cold_mean": float(np.mean(e0)) if e0.size else float("nan"),
            "Cv_cold": float((betas[0] ** 2) * np.var(e0, ddof=1)) if e0.size > 1 else float("nan"),
            "E_mid_mean": float(np.mean(em)) if em.size else float("nan"),
            "Cv_mid": float((betas[mid_slot] ** 2) * np.var(em, ddof=1)) if em.size > 1 else float("nan"),
            "E_hot_mean": float(np.mean(eh)) if eh.size else float("nan"),
            "E_min_all": float(np.min(all_e)) if all_e.size else float("nan"),
            f"{y_col_prefix}_cold_mean": float(np.mean(y0)) if y0.size else float("nan"),
            "round_trips": total_rt,
            "wall_seconds": float(s_meta["wall_seconds"]) if "wall_seconds" in s_meta else float("nan"),
            "updates_per_second": (
                float(s_meta["updates_per_second"]) if "updates_per_second" in s_meta else float("nan")
            ),
            "max_energy_drift": float(s_meta["max_energy_drift"]) if "max_energy_drift" in s_meta else float("nan"),
            "wham_converged": bool(wres.converged),
            "wham_n_iter": int(wres.n_iter),
            "wham_max_delta": float(wres.max_delta),
        }
        stat_rows.append(row)

    return {
        "wham_results": wham_results,
        "hist_ladder": hist_ladder,
        "hist_target": hist_target,
        "hist_targets": hist_targets,
        "per_run_stats": pd.DataFrame(stat_rows),
    }
