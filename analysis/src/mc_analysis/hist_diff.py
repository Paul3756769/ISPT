"""Split-half and full-power 2D histogram difference significance tests."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


@dataclass
class RegionalDiffResult:
    """Statistical comparison between two ensembles of 2D probability histograms."""

    diff_mean: np.ndarray
    se: np.ndarray
    t_stat: np.ndarray
    p_values: np.ndarray
    q_values: np.ndarray
    sig_mask: np.ndarray
    active_mask: np.ndarray
    n_a: int
    n_b: int
    n_sig_bins: int
    n_active_bins: int
    tv_distance: float
    js_divergence: float
    perm_p_value: float


def benjamini_hochberg(p_values: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    """Apply Benjamini-Hochberg FDR adjustment across active bins."""
    q = np.ones_like(p_values, dtype=float)
    p_active = p_values[active_mask]
    m = p_active.size
    if m == 0:
        return q
    order = np.argsort(p_active)
    ranked = p_active[order]
    ranks = np.arange(1, m + 1, dtype=float)
    adj = ranked * (float(m) / ranks)
    # Enforce monotonicity from largest rank downward
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out_active = np.empty(m, dtype=float)
    out_active[order] = adj
    q[active_mask] = out_active
    return q


def _jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Symmetric base-2 Jensen-Shannon divergence in [0, 1] for non-negative histograms."""
    ps = float(p.sum())
    qs = float(q.sum())
    if ps <= 0.0 or qs <= 0.0:
        return float("nan")
    pn = p / ps
    qn = q / qs
    m = 0.5 * (pn + qn)
    mask_p = (pn > 0.0) & (m > 0.0)
    mask_q = (qn > 0.0) & (m > 0.0)
    kl_pm = float(np.sum(pn[mask_p] * np.log2(pn[mask_p] / m[mask_p])))
    kl_qm = float(np.sum(qn[mask_q] * np.log2(qn[mask_q] / m[mask_q])))
    return float(max(0.0, 0.5 * (kl_pm + kl_qm)))


def compare_histogram_groups(
    group_a: np.ndarray,
    group_b: np.ndarray,
    alpha: float = 0.05,
    use_fdr: bool = True,
    min_prob: float = 1e-9,
    n_perm: int = 2000,
    seed: int = 42,
) -> RegionalDiffResult:
    """Compare two sets of 2D histograms via Welch's t-test, BH-FDR, and permutation TV test."""
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)
    if a.ndim != 3 or b.ndim != 3 or a.shape[1:] != b.shape[1:]:
        raise ValueError("group_a and group_b must have shape (n, nx, ny) with matching (nx, ny).")
    n_a, n_b = a.shape[0], b.shape[0]
    if n_a < 2 or n_b < 2:
        raise ValueError("Each histogram group requires at least 2 independent runs.")

    mean_a = np.mean(a, axis=0)
    mean_b = np.mean(b, axis=0)
    var_a = np.var(a, axis=0, ddof=1)
    var_b = np.var(b, axis=0, ddof=1)
    diff_mean = mean_a - mean_b

    se_a = var_a / float(n_a)
    se_b = var_b / float(n_b)
    se_sq = se_a + se_b
    se = np.sqrt(se_sq)

    active_mask = (mean_a > min_prob) | (mean_b > min_prob)

    t_stat = np.zeros_like(diff_mean, dtype=float)
    p_values = np.ones_like(diff_mean, dtype=float)

    nz = active_mask & (se > 0.0)
    if np.any(nz):
        t_vals = diff_mean[nz] / se[nz]
        t_stat[nz] = t_vals
        # Welch-Satterthwaite degrees of freedom
        denom = (se_a[nz] ** 2) / float(n_a - 1) + (se_b[nz] ** 2) / float(n_b - 1)
        df_w = np.where(denom > 0.0, (se_sq[nz] ** 2) / denom, float(n_a + n_b - 2))
        p_values[nz] = 2.0 * student_t.sf(np.abs(t_vals), df_w)

    # Guard exact-zero variance bins with a nonzero mean difference
    zero_var_diff = active_mask & (se == 0.0) & (np.abs(diff_mean) > 0.0)
    if np.any(zero_var_diff):
        t_stat[zero_var_diff] = np.sign(diff_mean[zero_var_diff]) * np.inf
        p_values[zero_var_diff] = 0.0

    q_values = benjamini_hochberg(p_values, active_mask)
    if use_fdr:
        sig_mask = active_mask & (q_values < alpha)
    else:
        sig_mask = active_mask & (p_values < alpha)

    tv_obs = 0.5 * float(np.sum(np.abs(diff_mean)))
    js_div = _jensen_shannon_divergence(mean_a, mean_b)

    # Global permutation test on Total Variation distance
    pooled = np.concatenate([a, b], axis=0).reshape(n_a + n_b, -1)
    n_tot = n_a + n_b
    sum_tot = np.sum(pooled, axis=0)
    total_comb = math.comb(n_tot, n_a)
    inv_na = 1.0 / float(n_a)
    inv_nb = 1.0 / float(n_b)
    tol = 1e-15

    if total_comb <= n_perm:
        count_ge = 0
        for idx in itertools.combinations(range(n_tot), n_a):
            sum_a = pooled[list(idx)].sum(axis=0)
            sum_b = sum_tot - sum_a
            tv_p = 0.5 * float(np.sum(np.abs(sum_a * inv_na - sum_b * inv_nb)))
            if tv_p >= tv_obs - tol:
                count_ge += 1
        perm_p = float(count_ge) / float(total_comb)
    else:
        rng = np.random.default_rng(seed)
        count_ge = 0
        for _ in range(n_perm):
            idx = rng.choice(n_tot, size=n_a, replace=False)
            sum_a = pooled[idx].sum(axis=0)
            sum_b = sum_tot - sum_a
            tv_p = 0.5 * float(np.sum(np.abs(sum_a * inv_na - sum_b * inv_nb)))
            if tv_p >= tv_obs - tol:
                count_ge += 1
        perm_p = float(1 + count_ge) / float(1 + n_perm)

    return RegionalDiffResult(
        diff_mean=diff_mean,
        se=se,
        t_stat=t_stat,
        p_values=p_values,
        q_values=q_values,
        sig_mask=sig_mask,
        active_mask=active_mask,
        n_a=n_a,
        n_b=n_b,
        n_sig_bins=int(np.sum(sig_mask)),
        n_active_bins=int(np.sum(active_mask)),
        tv_distance=tv_obs,
        js_divergence=js_div,
        perm_p_value=perm_p,
    )


def build_diff_matrix(
    method_hists: Dict[str, np.ndarray],
    method_names: Sequence[str] | None = None,
    mode: str = "strict_5v5",
    alpha: float = 0.05,
    use_fdr: bool = True,
    min_prob: float = 1e-9,
    n_perm: int = 2000,
    seed: int = 42,
) -> Tuple[Dict[Tuple[str, str], RegionalDiffResult], pd.DataFrame]:
    """Compute a pairwise 4x4 (or NxN) matrix of regional histogram differences.

    Modes:
      - ``"strict_5v5"``: Every cell (a, b) compares first half of a vs. second half of b.
      - ``"full_10v10"``: Diagonal (a, a) compares first half vs. second half of a
        (null control), while off-diagonal (a, b) compares all runs of a vs. all runs of b.
    """
    if mode not in ("strict_5v5", "full_10v10"):
        raise ValueError(f"Unsupported mode '{mode}'. Use 'strict_5v5' or 'full_10v10'.")
    names = list(method_names) if method_names is not None else list(method_hists.keys())
    diff_dict: Dict[Tuple[str, str], RegionalDiffResult] = {}
    rows = []

    for i, a_name in enumerate(names):
        ha = np.asarray(method_hists[a_name], dtype=float)
        half_a = ha.shape[0] // 2
        if half_a < 2:
            raise ValueError(f"Method '{a_name}' needs at least 4 runs for split-half analysis.")
        for j, b_name in enumerate(names):
            hb = np.asarray(method_hists[b_name], dtype=float)
            half_b = hb.shape[0] // 2
            if half_b < 2:
                raise ValueError(f"Method '{b_name}' needs at least 4 runs for split-half analysis.")

            if mode == "strict_5v5" or a_name == b_name:
                ga = ha[:half_a]
                gb = hb[half_b : 2 * half_b]
            else:
                ga = ha
                gb = hb

            cell_seed = seed + 97 * i + 13 * j
            res = compare_histogram_groups(
                ga,
                gb,
                alpha=alpha,
                use_fdr=use_fdr,
                min_prob=min_prob,
                n_perm=n_perm,
                seed=cell_seed,
            )
            diff_dict[(a_name, b_name)] = res
            rows.append({
                "row_method": a_name,
                "col_method": b_name,
                "mode": mode,
                "is_diagonal": (a_name == b_name),
                "n_a": res.n_a,
                "n_b": res.n_b,
                "n_active_bins": res.n_active_bins,
                "n_sig_bins": res.n_sig_bins,
                "sig_frac": (
                    float(res.n_sig_bins) / float(res.n_active_bins) if res.n_active_bins > 0 else 0.0
                ),
                "tv_distance": res.tv_distance,
                "js_divergence": res.js_divergence,
                "perm_p_value": res.perm_p_value,
            })

    return diff_dict, pd.DataFrame(rows)
