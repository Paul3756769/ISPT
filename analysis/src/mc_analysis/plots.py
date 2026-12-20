"""Publication-ready matplotlib plots (including log-scale 2D phase-space heatmaps)."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List, Sequence, Tuple

import matplotlib
if "ipykernel" not in sys.modules and "IPython" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize, SymLogNorm
import numpy as np
import pandas as pd

from mc_analysis.diagnostics import blocking_analysis
from mc_analysis.hist_diff import RegionalDiffResult
from mc_analysis.io import SimulationRun


def _save_or_close(fig: plt.Figure, out_path: str | Path | None) -> plt.Figure:
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_phase_space_log(
    run: SimulationRun,
    slots: Sequence[int] | None = None,
    y_col_prefix: str = "gyration",
    burn_in: float = 0.2,
    n_bins: int = 80,
    clip_percentiles: Tuple[float, float] = (0.2, 99.8),
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Plot 2D (E, observable) phase-space density with a shared logarithmic color scale."""
    df = run.combined(burn_in=burn_in)
    if slots is None:
        # Show up to 4 evenly spaced representative temperature slots for large ladders
        if run.n_replicas <= 6:
            slots = list(range(run.n_replicas))
        else:
            slots = sorted(set(np.linspace(0, run.n_replicas - 1, 4, dtype=int).tolist()))

    pairs = []
    labels = []
    for s in slots:
        ex_col = f"E_{s}"
        ey_col = f"{y_col_prefix}_{s}"
        if ex_col not in df.columns or ey_col not in df.columns:
            continue
        clean = df[[ex_col, ey_col]].replace([np.inf, -np.inf], np.nan).dropna()
        if clean.empty:
            continue
        pairs.append((clean[ex_col].to_numpy(dtype=float), clean[ey_col].to_numpy(dtype=float)))
        beta = run.betas[s]
        labels.append(f"slot {s} (beta={beta:.2f}, kT={1.0/beta:.3f})")

    if not pairs:
        raise ValueError(f"No valid (E_i, {y_col_prefix}_i) pairs found in run {run.name}.")

    all_x = np.concatenate([x for x, _ in pairs])
    all_y = np.concatenate([y for _, y in pairs])
    x_lo, x_hi = np.percentile(all_x, clip_percentiles)
    y_lo, y_hi = np.percentile(all_y, clip_percentiles)
    if x_lo == x_hi:
        x_lo, x_hi = x_lo - 0.5, x_hi + 0.5
    if y_lo == y_hi:
        y_lo, y_hi = y_lo - 0.5, y_hi + 0.5
    x_edges = np.linspace(x_lo, x_hi, n_bins + 1)
    y_edges = np.linspace(y_lo, y_hi, n_bins + 1)

    hists = [np.histogram2d(x, y, bins=[x_edges, y_edges])[0] for x, y in pairs]
    global_max = max(1.0, max(float(h.max()) for h in hists))
    norm = LogNorm(vmin=1.0, vmax=global_max)
    cmap = plt.get_cmap("inferno").with_extremes(bad="#111118")

    n_panels = len(hists)
    n_cols = 2 if n_panels > 1 else 1
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(5.5 * n_cols, 4.4 * n_rows), sharex=True, sharey=True, constrained_layout=True
    )
    flat_axes = np.atleast_1d(axes).ravel()
    im = None
    for ax, hist, label in zip(flat_axes, hists, labels):
        masked = np.ma.masked_less_equal(hist.T, 0.0)
        im = ax.pcolormesh(x_edges, y_edges, masked, norm=norm, cmap=cmap, shading="flat")
        ax.set_facecolor("#111118")
        ax.set_title(label)
        ax.set_xlabel("Energy E")
        ax.set_ylabel(y_col_prefix)
    for ax in flat_axes[n_panels:]:
        ax.set_visible(False)
    if im is not None:
        fig.colorbar(im, ax=flat_axes[:n_panels].tolist(), label="Counts (log scale)", pad=0.02)
    fig.suptitle(f"{run.name} ({run.algorithm}) — Log-Scale Phase Space", fontsize=13)
    return _save_or_close(fig, out_path)


def plot_thermo_comparison(
    summaries: Dict[str, pd.DataFrame],
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Plot <E>(kT) and Cv(kT) across one or more runs."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for label, df in summaries.items():
        s = df.sort_values("kT")
        axes[0].errorbar(s["kT"], s["E_mean"], yerr=s["E_err"], fmt="o-", ms=3, capsize=2, label=label)
        axes[1].plot(s["kT"], s["Cv"], "o-", ms=3, label=label)
    axes[0].set_xlabel("kT")
    axes[0].set_ylabel("<E>")
    axes[0].set_title("Mean Energy vs. Temperature")
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("kT")
    axes[1].set_ylabel("Cv = beta^2 Var(E)")
    axes[1].set_title("Heat Capacity vs. Temperature")
    axes[1].legend(fontsize=8)
    return _save_or_close(fig, out_path)


def plot_swap_rates(
    swap_df: pd.DataFrame,
    title: str = "PT Pairwise Swap Acceptance Rates",
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Plot per-pair PT swap acceptance rates across the temperature ladder."""
    fig, ax = plt.subplots(figsize=(8.5, 4.2), constrained_layout=True)
    if not swap_df.empty:
        grouped = swap_df.groupby("beta_low", as_index=False)["swap_rate"].mean().sort_values("beta_low", ascending=False)
        ax.plot(grouped["beta_low"], grouped["swap_rate"], "o-", ms=4)
        ax.axhline(0.2, color="gray", ls="--", lw=0.9, label="0.2 guide")
        ax.legend(fontsize=8)
    ax.set_xlabel("beta (lower-T member of pair)")
    ax.set_ylabel("Acceptance rate")
    ax.set_ylim(0.0, 1.0)
    ax.set_title(title)
    return _save_or_close(fig, out_path)


def plot_blocking(
    ts: np.ndarray,
    label: str = "E",
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Plot Flyvbjerg-Petersen blocking standard error curve."""
    sizes, errs, plateau = blocking_analysis(ts)
    fig, ax = plt.subplots(figsize=(7.2, 4.0), constrained_layout=True)
    ax.semilogx(sizes, errs, "o-", ms=4, label=f"{label} blocking error")
    ax.axhline(plateau, color="crimson", ls="--", lw=0.9, label=f"plateau={plateau:.4g}")
    ax.set_xlabel("Block size")
    ax.set_ylabel("Standard error estimate")
    ax.set_title("Flyvbjerg–Petersen Blocking Analysis")
    ax.legend(fontsize=8)
    return _save_or_close(fig, out_path)


def plot_wham_heatmaps_grid(
    method_hists: Dict[str, np.ndarray],
    e_edges: np.ndarray,
    y_edges: np.ndarray,
    title: str = "WHAM-Reweighted Phase-Space Density (log scale)",
    y_label: str = "Rg",
    e_ref_line: float | None = None,
    e_ref_label: str | None = None,
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Plot a grid of per-method mean WHAM-reweighted 2D histograms on a shared LogNorm scale."""
    names = list(method_hists.keys())
    means = {name: np.mean(np.asarray(method_hists[name], dtype=float), axis=0) for name in names}

    pos_vals = np.concatenate([m[m > 0.0] for m in means.values() if np.any(m > 0.0)])
    if pos_vals.size > 0:
        vmin = max(float(np.percentile(pos_vals, 2.0)), float(pos_vals.max()) * 1e-6)
        vmax = float(pos_vals.max())
        if vmin >= vmax:
            vmin = vmax * 1e-3
    else:
        vmin, vmax = 1e-6, 1.0

    norm = LogNorm(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("inferno").with_extremes(bad="#111118")

    n_panels = len(names)
    n_cols = 2 if n_panels > 1 else 1
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(5.8 * n_cols, 4.6 * n_rows), sharex=True, sharey=True, constrained_layout=True
    )
    flat_axes = np.atleast_1d(axes).ravel()
    im = None
    for ax, name in zip(flat_axes, names):
        h = means[name]
        masked = np.ma.masked_less_equal(h.T, 0.0)
        im = ax.pcolormesh(e_edges, y_edges, masked, norm=norm, cmap=cmap, shading="flat")
        ax.set_facecolor("#111118")
        if e_ref_line is not None:
            ax.axvline(
                e_ref_line,
                color="#00e5ff",
                ls="--",
                lw=1.1,
                alpha=0.9,
                label=e_ref_label or f"E_min = {e_ref_line:.6f}",
            )
            ax.legend(fontsize=7.5, loc="upper right", facecolor="#111118", edgecolor="#555566", labelcolor="white")
        n_runs = int(np.asarray(method_hists[name]).shape[0])
        ax.set_title(f"{name} (mean of {n_runs} runs)")
        ax.set_xlabel("Energy E")
        ax.set_ylabel(y_label)
    for ax in flat_axes[n_panels:]:
        ax.set_visible(False)
    if im is not None:
        fig.colorbar(im, ax=flat_axes[:n_panels].tolist(), label="WHAM probability density (log scale)", pad=0.02)
    fig.suptitle(title, fontsize=13)
    return _save_or_close(fig, out_path)


def plot_4x4_significant_differences(
    diff_matrix: Dict[Tuple[str, str], RegionalDiffResult],
    method_names: Sequence[str],
    e_edges: np.ndarray,
    y_edges: np.ndarray,
    pooled_density: np.ndarray | None = None,
    value: str = "diff",
    alpha: float = 0.05,
    use_fdr: bool = True,
    title: str = "Statistically Significant Regional Differences (Row - Col)",
    y_label: str = "Rg",
    e_ref_line: float | None = None,
    e_ref_label: str | None = None,
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Plot an NxN (typically 4x4) matrix of FDR-masked significant histogram differences.

    Non-significant bins are masked to neutral light gray so only statistically
    significant regional differences stand out on a diverging RdBu_r scale.
    """
    if value not in ("diff", "t_stat"):
        raise ValueError("value must be 'diff' or 't_stat'.")
    names = list(method_names)
    n = len(names)

    # Determine symmetric color scale across all significant bins in the matrix
    sig_vals = []
    for a_name in names:
        for b_name in names:
            res = diff_matrix[(a_name, b_name)]
            arr = res.diff_mean if value == "diff" else res.t_stat
            finite_sig = arr[res.sig_mask & np.isfinite(arr)]
            if finite_sig.size > 0:
                sig_vals.append(np.abs(finite_sig))

    if sig_vals:
        all_abs = np.concatenate(sig_vals)
        if value == "diff":
            vmax = float(np.max(all_abs))
            linthresh = max(float(np.percentile(all_abs, 20.0)), vmax * 1e-3, 1e-6)
            if linthresh >= vmax:
                linthresh = vmax * 0.1
            norm = SymLogNorm(linthresh=linthresh, vmin=-vmax, vmax=vmax)
            cbar_label = "Significant ΔP = P(row) − P(col) (SymLogNorm)"
        else:
            vmax = max(float(np.percentile(all_abs, 98.0)), 3.0)
            norm = Normalize(vmin=-vmax, vmax=vmax)
            cbar_label = "Significant Welch t-statistic (row − col)"
    else:
        if value == "diff":
            norm = SymLogNorm(linthresh=1e-4, vmin=-1e-2, vmax=1e-2)
            cbar_label = "Significant ΔP = P(row) − P(col) (SymLogNorm)"
        else:
            norm = Normalize(vmin=-4.0, vmax=4.0)
            cbar_label = "Significant Welch t-statistic (row − col)"

    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#efeff4")
    e_centers = 0.5 * (e_edges[:-1] + e_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    contour_levels = None
    if pooled_density is not None:
        pd_pos = pooled_density[pooled_density > 0.0]
        if pd_pos.size > 0:
            c_hi = float(np.max(pd_pos))
            c_lo = max(float(np.percentile(pd_pos, 30.0)), c_hi * 1e-3)
            if c_lo < c_hi:
                contour_levels = np.geomspace(c_lo, c_hi * 0.85, 4)

    fig, axes = plt.subplots(
        n, n, figsize=(3.6 * n + 1.2, 3.2 * n + 0.8), sharex=True, sharey=True, constrained_layout=True
    )
    axes_2d = np.atleast_2d(axes)
    if n == 1:
        axes_2d = axes_2d.reshape(1, 1)

    im = None
    for i, a_name in enumerate(names):
        for j, b_name in enumerate(names):
            ax = axes_2d[i, j]
            res = diff_matrix[(a_name, b_name)]
            arr = res.diff_mean if value == "diff" else res.t_stat
            if value == "t_stat":
                finite_cap = float(norm.vmax) if norm.vmax is not None else 10.0
                arr = np.where(np.isinf(arr), np.sign(arr) * finite_cap, arr)

            masked = np.ma.masked_where(~res.sig_mask, arr).T
            im = ax.pcolormesh(e_edges, y_edges, masked, norm=norm, cmap=cmap, shading="flat")
            ax.set_facecolor("#efeff4")

            if contour_levels is not None and pooled_density is not None:
                ax.contour(
                    e_centers,
                    y_centers,
                    pooled_density.T,
                    levels=contour_levels,
                    colors="#222233",
                    linewidths=0.45,
                    alpha=0.45,
                )

            if e_ref_line is not None and e_edges[0] <= e_ref_line <= e_edges[-1]:
                ax.axvline(e_ref_line, color="#8b0000", ls="--", lw=0.85, alpha=0.75)

            p_txt = f"{res.perm_p_value:.3f}" if res.perm_p_value >= 0.001 else "<0.001"
            tag = "null " if i == j else ""
            ax.text(
                0.02,
                0.97,
                f"{tag}{res.n_a}v{res.n_b} | sig {res.n_sig_bins}/{res.n_active_bins}\n"
                f"TV={res.tv_distance:.3f} | p={p_txt}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=7.0,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#bbbbcc", alpha=0.84, lw=0.6),
            )

            if i == j:
                for spine in ax.spines.values():
                    spine.set_edgecolor("#444466")
                    spine.set_linewidth(1.5)
                    spine.set_linestyle("--")

            if i == 0:
                ax.set_title(f"Col: {b_name}", fontsize=10, fontweight="bold")
            if i == n - 1:
                ax.set_xlabel("Energy E", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"Row: {a_name}\n{y_label}", fontsize=9)

    if im is not None:
        fig.colorbar(im, ax=axes_2d.ravel().tolist(), label=cbar_label, pad=0.015, fraction=0.025)
    crit_txt = f"BH-FDR q < {alpha:g}" if use_fdr else f"Welch p < {alpha:g}, unadjusted"
    ref_suffix = f" | {e_ref_label or f'E_min={e_ref_line:.6f}'}" if e_ref_line is not None else ""
    fig.suptitle(f"{title} ({crit_txt}){ref_suffix}", fontsize=13)
    return _save_or_close(fig, out_path)


def plot_relaxation_curves(
    curves: Dict[str, Tuple[np.ndarray, np.ndarray]],
    eq_reference: float | None = None,
    title: str = "Periodic Relaxation Curve",
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Plot mean relaxation curves R_E(t) with shaded standard error bands."""
    fig, ax = plt.subplots(figsize=(9.5, 4.6), constrained_layout=True)
    for label, (mean, err) in curves.items():
        t = np.arange(len(mean))
        ax.plot(t, mean, lw=1.1, label=label)
        ax.fill_between(t, mean - err, mean + err, alpha=0.2)
    if eq_reference is not None:
        ax.axhline(eq_reference, color="black", ls="--", lw=0.9, label=f"equilibrium={eq_reference:.3f}")
    ax.set_xlabel("Step within period")
    ax.set_ylabel("Mean Energy <E>(t)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return _save_or_close(fig, out_path)


def plot_thermalization_curves(
    runs: Sequence[SimulationRun],
    slots: Sequence[int] | None = None,
    burn_in: float = 0.2,
    start_frac: float = 0.0,
    x_col: str = "sweeps",
    title: str = "Energy Thermalisation Curves (Mean ± SEM across Runs)",
    e_ref_line: float | None = None,
    e_ref_label: str | None = None,
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Plot ensemble mean +/- SEM of E(t) across sample runs for selected slots.

    Using ``x_col="sweeps"`` (default) converts per-replica local moves ``time_0``
    into MC sweeps (``time_0 / c_size``) so PT, PINS, and PINS-D all share the exact
    same physical x-axis. Set ``start_frac`` (in ``[0, 1)``) to trim the initial
    transient and zoom into the remainder of the run.
    """
    if not runs:
        raise ValueError("runs must contain at least one SimulationRun.")
    if not (0.0 <= start_frac < 1.0):
        raise ValueError("start_frac must satisfy 0.0 <= start_frac < 1.0.")
    if slots is None:
        nr = runs[0].n_replicas
        slot_list = sorted({0, nr // 3, (2 * nr) // 3, nr - 1}) if nr > 0 else [0]
    else:
        slot_list = list(slots)

    n_panels = len(slot_list)
    n_cols = 2 if n_panels > 1 else 1
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(6.2 * n_cols, 4.1 * n_rows), sharex=True, constrained_layout=True
    )
    flat_axes = np.atleast_1d(axes).ravel()

    for ax, s in zip(flat_axes, slot_list):
        burn_x: float | None = None
        panel_min = float("inf")
        x_label = "MC sweeps"
        for run in runs:
            dfs = [df for df in run.dataframes if not df.empty and f"E_{s}" in df.columns]
            if not dfs:
                continue
            min_len = min(len(df) for df in dfs)
            if min_len == 0:
                continue
            start_idx = min(int(min_len * start_frac), min_len - 1)
            mat = np.stack([df[f"E_{s}"].iloc[start_idx:min_len].to_numpy(dtype=float) for df in dfs], axis=0)
            n_samples = mat.shape[0]
            mean = np.nanmean(mat, axis=0)
            sem = (
                np.nanstd(mat, axis=0, ddof=1) / np.sqrt(float(n_samples))
                if n_samples > 1
                else np.zeros_like(mean)
            )
            if np.any(np.isfinite(mean - sem)):
                panel_min = min(panel_min, float(np.nanmin(mean - sem)))

            # Build physically aligned x-axis
            if x_col == "sweeps" and "time_0" in dfs[0].columns:
                c_size = float(
                    run.metadata.get("config", {}).get("parameters", {}).get("c_size", 1)
                ) if isinstance(run.metadata, dict) else 1.0
                if c_size <= 0:
                    c_size = 1.0
                x_full = dfs[0]["time_0"].iloc[:min_len].to_numpy(dtype=float) / c_size
                x_label = "MC sweeps (local moves / N_atoms)"
            elif x_col in dfs[0].columns:
                x_full = dfs[0][x_col].iloc[:min_len].to_numpy(dtype=float)
                x_label = x_col
            else:
                x_full = np.arange(min_len, dtype=float)
                x_label = "Measurement index"

            x = x_full[start_idx:min_len]
            ax.plot(x, mean, lw=1.2, label=f"{run.name} (n={n_samples})")
            ax.fill_between(x, mean - sem, mean + sem, alpha=0.22)
            if burn_x is None and 0.0 < burn_in < 1.0:
                burn_idx = min(int(min_len * burn_in), min_len - 1)
                if burn_idx >= start_idx:
                    burn_x = float(x_full[burn_idx])

        if e_ref_line is not None and (s == 0 or (np.isfinite(panel_min) and e_ref_line >= panel_min - 8.0)):
            ax.axhline(
                e_ref_line,
                color="crimson",
                ls=":",
                lw=1.1,
                label=e_ref_label or f"E_min = {e_ref_line:.6f}",
            )
        if burn_x is not None:
            ax.axvline(burn_x, color="black", ls="--", lw=0.9, label=f"burn-in ({burn_in:.0%})")
        beta = runs[0].betas[s]
        ax.set_title(f"slot {s} (beta={beta:.2f}, kT={1.0/beta:.3f})")
        ax.set_xlabel(x_label)
        ax.set_ylabel("Mean Energy <E>(t)")
        ax.legend(fontsize=7.5, loc="best")

    for ax in flat_axes[n_panels:]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=13)
    return _save_or_close(fig, out_path)


def plot_phase_space_with_minima(
    method_hists: Dict[str, np.ndarray],
    e_edges: np.ndarray,
    y_edges: np.ndarray,
    minima_df: pd.DataFrame,
    title: str = "WHAM-Reweighted (E, Rg) Density with Theoretical Minima",
    y_label: str = "Rg",
    use_total_energy: bool = True,
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Plot a 2x2 LogNorm WHAM density grid overlaid with theoretical cluster minima."""
    names = list(method_hists.keys())
    means = {name: np.mean(np.asarray(method_hists[name], dtype=float), axis=0) for name in names}
    e_col = "E_tot" if (use_total_energy and "E_tot" in minima_df.columns) else "E_lj"

    pos_vals = np.concatenate([m[m > 0.0] for m in means.values() if np.any(m > 0.0)])
    if pos_vals.size > 0:
        vmin = max(float(np.percentile(pos_vals, 2.0)), float(pos_vals.max()) * 1e-6)
        vmax = float(pos_vals.max())
        if vmin >= vmax:
            vmin = vmax * 1e-3
    else:
        vmin, vmax = 1e-6, 1.0

    norm = LogNorm(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("inferno").with_extremes(bad="#111118")

    n_panels = len(names)
    n_cols = 2 if n_panels > 1 else 1
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(6.0 * n_cols, 4.7 * n_rows), sharex=True, sharey=True, constrained_layout=True
    )
    flat_axes = np.atleast_1d(axes).ravel()
    im = None
    min_e = float(minima_df[e_col].min()) if not minima_df.empty else None

    for ax, name in zip(flat_axes, names):
        h = means[name]
        masked = np.ma.masked_less_equal(h.T, 0.0)
        im = ax.pcolormesh(e_edges, y_edges, masked, norm=norm, cmap=cmap, shading="flat")
        ax.set_facecolor("#111118")

        if min_e is not None:
            ax.axvline(min_e, color="#00e5ff", ls="--", lw=0.9, alpha=0.7)
        if not minima_df.empty:
            ax.scatter(
                minima_df[e_col],
                minima_df["Rg"],
                marker="*",
                s=190,
                c="#00e5ff",
                edgecolors="black",
                linewidths=0.7,
                zorder=5,
                label="Wales minima",
            )
            for _, mrow in minima_df.head(10).iterrows():
                ax.annotate(
                    f"#{int(mrow['rank'])}",
                    (float(mrow[e_col]), float(mrow["Rg"])),
                    xytext=(5, 5),
                    textcoords="offset points",
                    color="#e0ffff",
                    fontsize=7.5,
                    fontweight="bold",
                )
            ax.legend(fontsize=7.5, loc="upper right", facecolor="#111118", edgecolor="#555566", labelcolor="white")

        n_runs = int(np.asarray(method_hists[name]).shape[0])
        ax.set_title(f"{name} (mean of {n_runs} runs)")
        ax.set_xlabel(f"Energy ({'E_LJ + E_box' if e_col == 'E_tot' else 'E_LJ'})")
        ax.set_ylabel(y_label)

    for ax in flat_axes[n_panels:]:
        ax.set_visible(False)
    if im is not None:
        fig.colorbar(im, ax=flat_axes[:n_panels].tolist(), label="WHAM probability density (log scale)", pad=0.02)
    fig.suptitle(title, fontsize=13)
    return _save_or_close(fig, out_path)


def plot_individual_histograms_grid(
    method_hists: Dict[str, np.ndarray],
    method_names: Sequence[str],
    e_edges: np.ndarray,
    y_edges: np.ndarray,
    title: str = "Individual Run WHAM-Reweighted Histograms (log scale)",
    y_label: str = "Rg",
    e_ref_line: float | None = None,
    minima_df: pd.DataFrame | None = None,
    use_total_energy: bool = True,
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Plot an (n_methods x n_runs) grid (e.g. 4x10) of individual run histograms on a shared LogNorm scale."""
    names = list(method_names)
    n_rows = len(names)
    n_cols = max(int(np.asarray(method_hists[nm]).shape[0]) for nm in names)

    all_pos = []
    for nm in names:
        arr = np.asarray(method_hists[nm], dtype=float)
        pos = arr[arr > 0.0]
        if pos.size > 0:
            all_pos.append(pos)
    if all_pos:
        concat_pos = np.concatenate(all_pos)
        vmax = float(np.max(concat_pos))
        vmin = max(float(np.percentile(concat_pos, 2.0)), vmax * 1e-5)
        if vmin >= vmax:
            vmin = vmax * 1e-3
    else:
        vmin, vmax = 1e-5, 1.0

    norm = LogNorm(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("inferno").with_extremes(bad="#111118")
    e_col = None
    if minima_df is not None and not minima_df.empty:
        e_col = "E_tot" if (use_total_energy and "E_tot" in minima_df.columns) else "E_lj"

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(2.3 * n_cols + 1.2, 2.35 * n_rows + 0.8),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    axes_2d = np.atleast_2d(axes).reshape(n_rows, n_cols)

    im = None
    for i, nm in enumerate(names):
        arr = np.asarray(method_hists[nm], dtype=float)
        n_avail = arr.shape[0]
        for j in range(n_cols):
            ax = axes_2d[i, j]
            if j >= n_avail:
                ax.set_visible(False)
                continue
            masked = np.ma.masked_less_equal(arr[j].T, 0.0)
            im = ax.pcolormesh(e_edges, y_edges, masked, norm=norm, cmap=cmap, shading="flat")
            ax.set_facecolor("#111118")
            if e_ref_line is not None and e_edges[0] <= e_ref_line <= e_edges[-1]:
                ax.axvline(e_ref_line, color="#00e5ff", ls="--", lw=0.75, alpha=0.8)
            if e_col is not None and minima_df is not None:
                ax.scatter(
                    minima_df[e_col],
                    minima_df["Rg"],
                    marker="*",
                    s=70,
                    c="#00e5ff",
                    edgecolors="black",
                    linewidths=0.45,
                    zorder=5,
                )
            if i == 0:
                ax.set_title(f"Run {j}", fontsize=9, fontweight="bold")
            if i == n_rows - 1:
                ax.set_xlabel("Energy E", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{nm}\n{y_label}", fontsize=9, fontweight="bold")
            ax.tick_params(labelsize=7)

    if im is not None:
        fig.colorbar(
            im,
            ax=axes_2d.ravel().tolist(),
            label="WHAM probability density (log scale)",
            pad=0.012,
            fraction=0.02,
        )
    fig.suptitle(title, fontsize=13)
    return _save_or_close(fig, out_path)
