"""Unit tests for the mc_analysis Python package."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mc_analysis.compare import compare_runs
from mc_analysis.diagnostics import (
    binning,
    block_bootstrap,
    blocking_analysis,
    effective_sample_size,
    integrated_autocorrelation_time,
)
from mc_analysis.io import load_run
from mc_analysis.plots import plot_phase_space_log
from mc_analysis.relaxation import (
    compare_relaxation_welch,
    cooling_integrals,
    periodic_mean_std_err,
)
from mc_analysis.thermo import compute_thermodynamics, histogram_overlap


def _simulate_ar1(n: int, phi: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    eps = rng.normal(size=n)
    x = np.empty(n, dtype=float)
    x[0] = eps[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + eps[i]
    return x


def test_tau_int_and_blocking_ar1() -> None:
    phi = 0.7
    x = _simulate_ar1(20000, phi=phi, seed=42)
    tau_expected = (1.0 + phi) / (1.0 - phi)
    tau = integrated_autocorrelation_time(x)
    assert tau == pytest.approx(tau_expected, rel=0.25)

    ess = effective_sample_size(x, tau_int=tau)
    assert 0 < ess < len(x)

    naive_err = np.std(x, ddof=1) / np.sqrt(len(x))
    _, _, block_err = blocking_analysis(x)
    assert block_err > naive_err * 1.5

    binned = binning(x, 100)
    assert binned.shape == (100,)

    mean, boot_err = block_bootstrap(x, np.mean, block_size=32, n_resamples=100, seed=1)
    assert mean == pytest.approx(float(np.mean(x)), abs=1e-12)
    assert boot_err > naive_err


def test_histogram_overlap() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(0.0, 1.0, size=5000)
    b = rng.normal(0.0, 1.0, size=5000)
    c = rng.normal(10.0, 0.5, size=5000)
    assert histogram_overlap(a, b) > 0.85
    assert histogram_overlap(a, c) < 0.01


def test_relaxation_integrals_and_welch() -> None:
    rng = np.random.default_rng(7)
    period = 100
    cooling = 50
    t = np.arange(period)
    fast = np.concatenate([5.0 * np.exp(-t[:cooling] / 5.0) + rng.normal(0, 0.1, cooling), np.zeros(period - cooling)] * 20)
    slow = np.concatenate([5.0 * np.exp(-t[:cooling] / 20.0) + rng.normal(0, 0.1, cooling), np.zeros(period - cooling)] * 20)

    mean, std, err = periodic_mean_std_err(fast, period)
    assert mean.shape == (period,)
    assert std.shape == (period,)
    assert err.shape == (period,)

    int_fast = cooling_integrals(fast, period, cooling, eq_reference=0.0)
    int_slow = cooling_integrals(slow, period, cooling, eq_reference=0.0)
    res = compare_relaxation_welch(int_slow, int_fast)
    assert res["diff_a_minus_b"] > 0.0
    assert res["p_value"] < 1e-10


def test_io_compare_and_log_heatmap(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    run_dirs = []
    for name, algo in [("run_pt", "pt"), ("run_pinsd", "pins_dual")]:
        rd = tmp_path / name
        rd.mkdir()
        dat = rd / "sample.dat"
        n = 400
        df = pd.DataFrame({
            "E_0": rng.normal(-40.0, 1.0, n),
            "gyration_0": rng.normal(1.08, 0.03, n),
            "E_1": rng.normal(-35.0, 2.0, n),
            "gyration_1": rng.normal(1.18, 0.05, n),
            "rtc_0": np.arange(n) // 50,
            "rtc_1": np.arange(n) // 60,
            "time": np.arange(n),
            "swap_rate_0_1": np.arange(n) // 4,
            "trial_count_0_1": np.arange(n) + 1,
        })
        df.to_csv(dat, sep=";", index=False)
        meta = {
            "model": "ljc",
            "algorithm": algo,
            "experiment": "equilibrium",
            "total_wall_seconds": 1.25,
            "max_energy_drift": 1e-12,
            "config": {
                "model": "ljc",
                "algorithm": algo,
                "experiment": "equilibrium",
                "data_format": {"delimiter": ";", "comment": "#"},
                "parameters": {"betas": [4.5, 3.0], "step_sizes": [0.05, 0.1]},
            },
            "samples": [{"filepath": str(dat), "seed": 42}],
        }
        (rd / "run_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        run_dirs.append(rd)

    runs = [load_run(d) for d in run_dirs]
    th = compute_thermodynamics(runs[0], burn_in=0.1)
    assert len(th) == 2
    assert "Rg_mean" in th.columns

    report_dir = tmp_path / "report"
    out = compare_runs(runs, burn_in=0.1, out_dir=report_dir)
    assert not out["thermo"].empty
    assert not out["round_trips"].empty
    assert (report_dir / "thermo_comparison.png").exists()
    assert (report_dir / "phase_space_log_run_pt.png").exists()
    assert (report_dir / "pt_swap_rates.png").exists()

    hm_path = tmp_path / "hm.png"
    plot_phase_space_log(runs[0], out_path=hm_path)
    assert hm_path.exists() and hm_path.stat().st_size > 0
