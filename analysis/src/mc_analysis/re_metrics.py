"""Replica-exchange mixing diagnostics: PT swap rates & round-trip counts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mc_analysis.io import SimulationRun


def swap_rate_summary(run: SimulationRun) -> pd.DataFrame:
    """Extract final cumulative per-pair PT swap acceptance rates (when present)."""
    rows = []
    for sample_idx, df in enumerate(run.dataframes):
        if df.empty:
            continue
        last = df.iloc[-1]
        for i in range(run.n_replicas - 1):
            acc_col = f"swap_rate_{i}_{i + 1}"
            tri_col = f"trial_count_{i}_{i + 1}"
            if acc_col not in df.columns or tri_col not in df.columns:
                continue
            acc = float(last[acc_col])
            trials = float(last[tri_col])
            rows.append({
                "run": run.name,
                "sample": sample_idx,
                "slot_low": i,
                "slot_high": i + 1,
                "beta_low": run.betas[i],
                "beta_high": run.betas[i + 1],
                "accepted": acc,
                "trials": trials,
                "swap_rate": acc / trials if trials > 0 else float("nan"),
            })
    return pd.DataFrame(rows)


def round_trip_summary(run: SimulationRun) -> pd.DataFrame:
    """Summarize total completed round trips and mean round-trip time from rtc_* columns."""
    rows = []
    for sample_idx, df in enumerate(run.dataframes):
        if df.empty:
            continue
        rtc_cols = [f"rtc_{i}" for i in range(run.n_replicas) if f"rtc_{i}" in df.columns]
        if not rtc_cols:
            continue
        last = df.iloc[-1]
        total_rt = float(sum(last[c] for c in rtc_cols))
        total_time = float(last["time"]) if "time" in df.columns else float(len(df))
        rows.append({
            "run": run.name,
            "algorithm": run.algorithm,
            "sample": sample_idx,
            "total_round_trips": total_rt,
            "round_trips_per_replica": total_rt / run.n_replicas if run.n_replicas else float("nan"),
            "total_time": total_time,
            "mean_round_trip_time": (
                (total_time * run.n_replicas) / total_rt if total_rt > 0 else float("inf")
            ),
        })
    return pd.DataFrame(rows)
