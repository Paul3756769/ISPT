"""Statistical analysis library for replica-exchange Monte Carlo simulations."""

from mc_analysis.io import SimulationRun, load_run
from mc_analysis.thermo import compute_thermodynamics, histogram_overlap
from mc_analysis.diagnostics import (
    binning,
    blocking_analysis,
    block_bootstrap,
    effective_sample_size,
    integrated_autocorrelation_time,
)
from mc_analysis.relaxation import (
    cooling_integrals,
    compare_relaxation_welch,
    periodic_mean_std_err,
    periodic_wrap,
)
from mc_analysis.re_metrics import round_trip_summary, swap_rate_summary
from mc_analysis.compare import compare_runs
from mc_analysis.wham import (
    WHAMResult,
    compute_per_run_wham,
    shared_phase_space_edges,
    solve_wham_1d,
    wham_ladder_averaged_histogram_2d,
    wham_reweighted_histogram_2d,
    wham_sample_weights,
    wham_thermodynamics,
)
from mc_analysis.hist_diff import (
    RegionalDiffResult,
    benjamini_hochberg,
    build_diff_matrix,
    compare_histogram_groups,
)
from mc_analysis.theory import (
    ClusterMinimum,
    lj_energy_and_rg,
    load_cluster_minima,
)

__all__ = [
    "SimulationRun",
    "load_run",
    "compute_thermodynamics",
    "histogram_overlap",
    "binning",
    "blocking_analysis",
    "block_bootstrap",
    "effective_sample_size",
    "integrated_autocorrelation_time",
    "periodic_wrap",
    "periodic_mean_std_err",
    "cooling_integrals",
    "compare_relaxation_welch",
    "swap_rate_summary",
    "round_trip_summary",
    "compare_runs",
    "WHAMResult",
    "solve_wham_1d",
    "wham_thermodynamics",
    "wham_sample_weights",
    "wham_reweighted_histogram_2d",
    "wham_ladder_averaged_histogram_2d",
    "shared_phase_space_edges",
    "compute_per_run_wham",
    "RegionalDiffResult",
    "benjamini_hochberg",
    "compare_histogram_groups",
    "build_diff_matrix",
    "ClusterMinimum",
    "lj_energy_and_rg",
    "load_cluster_minima",
]
