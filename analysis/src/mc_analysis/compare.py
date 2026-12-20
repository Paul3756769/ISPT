"""Multi-run comparison report generator for standalone C++ simulation runs."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd

from mc_analysis.io import SimulationRun
from mc_analysis.plots import plot_phase_space_log, plot_swap_rates, plot_thermo_comparison
from mc_analysis.re_metrics import round_trip_summary, swap_rate_summary
from mc_analysis.thermo import compute_thermodynamics


def compare_runs(
    runs: Sequence[SimulationRun],
    burn_in: float = 0.2,
    out_dir: str | Path | None = None,
) -> Dict[str, pd.DataFrame]:
    """Compute thermodynamic, autocorrelation, and round-trip comparisons across runs."""
    summaries: Dict[str, pd.DataFrame] = {}
    rt_frames: List[pd.DataFrame] = []
    swap_frames: List[pd.DataFrame] = []

    for run in runs:
        summaries[run.name] = compute_thermodynamics(run, burn_in=burn_in)
        rt = round_trip_summary(run)
        if not rt.empty:
            rt_frames.append(rt)
        sr = swap_rate_summary(run)
        if not sr.empty:
            swap_frames.append(sr)

    thermo_df = pd.concat(summaries.values(), ignore_index=True) if summaries else pd.DataFrame()
    rt_df = pd.concat(rt_frames, ignore_index=True) if rt_frames else pd.DataFrame()
    swap_df = pd.concat(swap_frames, ignore_index=True) if swap_frames else pd.DataFrame()

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        thermo_df.to_csv(out / "thermo_summary.csv", index=False)
        if not rt_df.empty:
            rt_df.to_csv(out / "round_trips.csv", index=False)
        if not swap_df.empty:
            swap_df.to_csv(out / "swap_rates.csv", index=False)

        plot_thermo_comparison(summaries, out_path=out / "thermo_comparison.png")

        for run in runs:
            cols = run.dataframes[0].columns if run.dataframes else []
            y_prefix = "gyration" if any(c.startswith("gyration_") for c in cols) else "order_param"
            if any(c.startswith(f"{y_prefix}_") for c in cols):
                plot_phase_space_log(
                    run,
                    y_col_prefix=y_prefix,
                    burn_in=burn_in,
                    out_path=out / f"phase_space_log_{run.name}.png",
                )

        if not swap_df.empty:
            plot_swap_rates(swap_df, out_path=out / "pt_swap_rates.png")

    return {"thermo": thermo_df, "round_trips": rt_df, "swap_rates": swap_df}
