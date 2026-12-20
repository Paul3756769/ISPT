"""Unit tests for WHAM reweighting and split-half/full-power 2D difference tests."""

from __future__ import annotations

from pathlib import Path

import json
import numpy as np
import pandas as pd
import pytest

from mc_analysis.hist_diff import benjamini_hochberg, build_diff_matrix, compare_histogram_groups
from mc_analysis.io import load_run
from mc_analysis.plots import (
    plot_4x4_significant_differences,
    plot_individual_histograms_grid,
    plot_phase_space_with_minima,
    plot_thermalization_curves,
    plot_wham_heatmaps_grid,
)
from mc_analysis.theory import lj_energy_and_rg, load_cluster_minima
from mc_analysis.wham import (
    compute_per_run_wham,
    shared_phase_space_edges,
    solve_wham_1d,
    wham_ladder_averaged_histogram_2d,
    wham_reweighted_histogram_2d,
    wham_thermodynamics,
)


def test_wham_analytical_gaussian_and_2d() -> None:
    """Recover exact <E>(beta), Cv(beta), and 2D density for a Gaussian DOS.

    For DOS(E) propto exp(-E^2 / (2 sigma^2)), canonical distribution at beta is
    N(mu = -beta * sigma^2, var = sigma^2), so <E>(beta) = -beta * sigma^2 and
    Cv(beta) = beta^2 * sigma^2. Let y | E ~ N(0.1 * E, 0.2^2).
    """
    rng = np.random.default_rng(1234)
    sigma = 1.5
    betas = np.array([0.2, 0.6, 1.0, 1.4, 1.8])
    energies_by_beta = []
    obs_by_beta = []
    n_per = 12000

    for b in betas:
        mu = -b * (sigma ** 2)
        e = rng.normal(mu, sigma, size=n_per)
        y = 0.1 * e + rng.normal(0.0, 0.2, size=n_per)
        energies_by_beta.append(e)
        obs_by_beta.append(y)

    wres = solve_wham_1d(energies_by_beta, betas, n_bins=180, tol=1e-10, max_iter=5000)
    assert wres.converged
    assert wres.max_delta < 1e-10

    target_betas = np.array([0.4, 0.8, 1.2, 1.6])
    th = wham_thermodynamics(wres, target_betas)
    expected_e = -target_betas * (sigma ** 2)
    expected_cv = (target_betas ** 2) * (sigma ** 2)
    np.testing.assert_allclose(th["E_mean"].to_numpy(), expected_e, atol=0.06)
    np.testing.assert_allclose(th["Cv"].to_numpy(), expected_cv, rtol=0.08)

    # Check 2D histogram reweighting at target beta = 1.0
    all_e = np.concatenate(energies_by_beta)
    all_y = np.concatenate(obs_by_beta)
    e_edges = np.linspace(-10.0, 5.0, 26)
    y_edges = np.linspace(-1.5, 1.0, 26)
    h2d = wham_reweighted_histogram_2d(all_e, all_y, betas, wres, 1.0, e_edges, y_edges)
    assert h2d.shape == (25, 25)
    assert h2d.sum() == pytest.approx(1.0, abs=1e-12)
    e_cent = 0.5 * (e_edges[:-1] + e_edges[1:])
    y_cent = 0.5 * (y_edges[:-1] + y_edges[1:])
    e_mean_2d = float(np.sum(h2d.sum(axis=1) * e_cent))
    y_mean_2d = float(np.sum(h2d.sum(axis=0) * y_cent))
    assert e_mean_2d == pytest.approx(-1.0 * sigma ** 2, abs=0.12)
    assert y_mean_2d == pytest.approx(-0.1 * sigma ** 2, abs=0.03)

    h_avg = wham_ladder_averaged_histogram_2d(all_e, all_y, betas, wres, e_edges, y_edges)
    assert h_avg.shape == (25, 25)
    assert h_avg.sum() == pytest.approx(1.0, abs=1e-12)


def test_benjamini_hochberg_and_split_half_modes() -> None:
    p = np.array([[0.001, 0.02, 0.5], [0.9, 0.0001, 0.04]])
    active = np.array([[True, True, True], [False, True, True]])
    q = benjamini_hochberg(p, active)
    assert q[1, 0] == 1.0
    assert q[1, 1] < 0.01
    assert np.all((q >= 0.0) & (q <= 1.0))

    # Build 4 synthetic methods x 10 runs on a 12x12 grid
    rng = np.random.default_rng(7)
    nx, ny = 12, 12
    base_probs = np.full((nx, ny), 1.0 / (nx * ny))
    shifted_probs = base_probs.copy()
    shifted_probs[2:5, 2:5] += 0.04
    shifted_probs[7:10, 7:10] -= 0.005
    shifted_probs = np.clip(shifted_probs, 1e-6, None)
    shifted_probs /= shifted_probs.sum()

    def sample_runs(probs: np.ndarray, n_runs: int = 10, counts: int = 5000) -> np.ndarray:
        flat = probs.ravel()
        out = rng.multinomial(counts, flat, size=n_runs).astype(float) / float(counts)
        return out.reshape(n_runs, nx, ny)

    hists = {
        "m_a": sample_runs(base_probs),
        "m_b": sample_runs(base_probs),
        "m_c": sample_runs(base_probs),
        "m_shift": sample_runs(shifted_probs),
    }
    names = ["m_a", "m_b", "m_c", "m_shift"]

    # Strict 5v5
    dm5, df5 = build_diff_matrix(hists, names, mode="strict_5v5", alpha=0.05, n_perm=500, seed=1)
    assert len(dm5) == 16
    assert len(df5) == 16
    for nm in names:
        assert dm5[(nm, nm)].n_a == 5 and dm5[(nm, nm)].n_b == 5
        assert dm5[(nm, nm)].n_sig_bins == 0
    # Under the null across 4 independent diagonals, at most 1 random split should dip below 0.05
    assert sum(dm5[(nm, nm)].perm_p_value < 0.05 for nm in names) <= 1
    assert np.median([dm5[(nm, nm)].perm_p_value for nm in names]) > 0.1

    ab = dm5[("m_a", "m_shift")]
    ba = dm5[("m_shift", "m_a")]
    assert ab.n_sig_bins > 0
    assert ba.n_sig_bins > 0
    assert ab.perm_p_value <= 0.02
    assert np.mean(ab.diff_mean[2:5, 2:5]) < 0.0
    assert np.mean(ba.diff_mean[2:5, 2:5]) > 0.0

    # Hybrid 10v10 off-diagonal + 5v5 diagonal
    dm10, df10 = build_diff_matrix(hists, names, mode="full_10v10", alpha=0.05, n_perm=400, seed=1)
    assert len(dm10) == 16
    for i in names:
        for j in names:
            if i == j:
                assert dm10[(i, j)].n_a == 5 and dm10[(i, j)].n_b == 5
            else:
                assert dm10[(i, j)].n_a == 10 and dm10[(i, j)].n_b == 10
    assert dm10[("m_a", "m_shift")].n_sig_bins >= ab.n_sig_bins
    assert df10["perm_p_value"].between(0.0, 1.0).all()

    # Direct compare_histogram_groups check
    res = compare_histogram_groups(hists["m_a"], hists["m_shift"], n_perm=300, seed=9)
    assert res.n_sig_bins > 0 and res.tv_distance > 0.05 and res.js_divergence > 0.01


def test_wham_and_4x4_plots(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    e_edges = np.linspace(-10.0, 0.0, 11)
    y_edges = np.linspace(0.0, 2.0, 11)
    base = np.full((10, 10), 0.01)
    shift = base.copy()
    shift[2:4, 2:4] += 0.05
    shift /= shift.sum()
    hists = {
        "pt_005": np.clip(base + rng.normal(0, 0.001, (10, 10, 10)), 1e-6, None),
        "pt_100": np.clip(base + rng.normal(0, 0.001, (10, 10, 10)), 1e-6, None),
        "pins_f4": np.clip(base + rng.normal(0, 0.001, (10, 10, 10)), 1e-6, None),
        "pins_d4": np.clip(shift + rng.normal(0, 0.001, (10, 10, 10)), 1e-6, None),
    }
    for k in hists:
        hists[k] /= hists[k].sum(axis=(1, 2), keepdims=True)
    names = list(hists.keys())
    pooled = np.mean(np.concatenate(list(hists.values()), axis=0), axis=0)

    p_grid = tmp_path / "wham_grid.png"
    plot_wham_heatmaps_grid(hists, e_edges, y_edges, out_path=p_grid)
    assert p_grid.exists() and p_grid.stat().st_size > 0

    dm, _ = build_diff_matrix(hists, names, mode="full_10v10", n_perm=200)
    p_diff = tmp_path / "diff_4x4.png"
    plot_4x4_significant_differences(
        dm, names, e_edges, y_edges, pooled_density=pooled, value="diff", out_path=p_diff
    )
    assert p_diff.exists() and p_diff.stat().st_size > 0

    p_t = tmp_path / "tstat_4x4.png"
    plot_4x4_significant_differences(
        dm, names, e_edges, y_edges, pooled_density=pooled, value="t_stat", out_path=p_t
    )
    assert p_t.exists() and p_t.stat().st_size > 0


def test_plot_thermalization_curves(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    runs = []
    for name, algo in [("pt_005", "pt"), ("pins_d4", "pins_dual")]:
        rd = tmp_path / name
        rd.mkdir()
        samples = []
        for s in range(4):
            n = 120
            t = np.arange(n, dtype=float)
            e0 = -165.0 + 15.0 * np.exp(-t / 15.0) + rng.normal(0.0, 0.5, n)
            e1 = -130.0 + 10.0 * np.exp(-t / 10.0) + rng.normal(0.0, 0.8, n)
            dat = rd / f"s{s}.dat"
            pd.DataFrame({"time": t, "E_0": e0, "E_1": e1}).to_csv(dat, sep=";", index=False)
            samples.append({"filepath": str(dat), "seed": 100 + s})
        meta = {
            "model": "ljc",
            "algorithm": algo,
            "experiment": "equilibrium",
            "config": {
                "model": "ljc",
                "algorithm": algo,
                "experiment": "equilibrium",
                "data_format": {"delimiter": ";", "comment": "#"},
                "parameters": {"betas": [20.0, 5.0]},
            },
            "samples": samples,
        }
        (rd / "run_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        runs.append(load_run(rd))

    out_png = tmp_path / "therm.png"
    plot_thermalization_curves(runs, slots=[0, 1], burn_in=0.2, out_path=out_png)
    assert out_png.exists() and out_png.stat().st_size > 0


def test_shared_edges_slots_and_extra_targets(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    rd = tmp_path / "mock_lj"
    rd.mkdir()
    betas = [20.0, 10.0, 5.0]
    samples = []
    for s in range(3):
        n = 300
        data = {"time": np.arange(n, dtype=float), "rtc_0": np.zeros(n), "rtc_1": np.zeros(n), "rtc_2": np.zeros(n)}
        for k, b in enumerate(betas):
            data[f"E_{k}"] = rng.normal(-170.0 + 4.0 * (20.0 - b), 0.8 + 0.1 * (20.0 - b), n)
            data[f"gyration_{k}"] = rng.normal(1.58 + 0.01 * (20.0 - b), 0.02, n)
        dat = rd / f"s{s}.dat"
        pd.DataFrame(data).to_csv(dat, sep=";", index=False)
        samples.append({"filepath": str(dat), "seed": s})
    meta = {
        "model": "ljc",
        "algorithm": "pt",
        "experiment": "equilibrium",
        "config": {
            "model": "ljc",
            "algorithm": "pt",
            "experiment": "equilibrium",
            "data_format": {"delimiter": ";", "comment": "#"},
            "parameters": {"betas": betas},
        },
        "samples": samples,
    }
    (rd / "run_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    run = load_run(rd)

    e_all, y_all = shared_phase_space_edges([run], n_bins_e=20, n_bins_y=20)
    e_cold, y_cold = shared_phase_space_edges([run], n_bins_e=16, n_bins_y=14, slots=[0], clip_percentiles=(0.0, 100.0))
    assert (e_cold[-1] - e_cold[0]) < (e_all[-1] - e_all[0])

    out = compute_per_run_wham(
        run,
        e_edges=e_all,
        y_edges=y_all,
        burn_in=0.1,
        n_wham_bins=80,
        extra_targets={"lowest_T": (20.0, e_cold, y_cold)},
    )
    assert out["hist_targets"]["lowest_T"].shape == (3, 16, 14)
    for s in range(3):
        assert out["hist_targets"]["lowest_T"][s].sum() == pytest.approx(1.0, abs=1e-12)


def test_load_cluster_minima_and_overlay_plot(tmp_path: Path) -> None:
    minima_file = Path("/workspace/experiments/05_ljc38_phase_space_wham/minima.dat")
    if minima_file.exists():
        mdf = load_cluster_minima(minima_file, c_size=38, box_size=2.65)
        assert len(mdf) >= 1
        assert float(mdf.iloc[0]["E_lj"]) == pytest.approx(-173.928427, abs=1e-5)
        assert float(mdf.iloc[0]["Rg"]) == pytest.approx(1.552899, abs=1e-5)

        e_edges = np.linspace(-174.5, -168.0, 11)
        y_edges = np.linspace(1.50, 1.65, 11)
        rng = np.random.default_rng(5)
        hists = {"pt_005": rng.random((4, 10, 10)), "pins_d4": rng.random((4, 10, 10))}
        for k in hists:
            hists[k] /= hists[k].sum(axis=(1, 2), keepdims=True)
        out_png = tmp_path / "minima_overlay.png"
        plot_phase_space_with_minima(hists, e_edges, y_edges, mdf, out_path=out_png)
        assert out_png.exists() and out_png.stat().st_size > 0

    # Test multi-block parser + lj_energy_and_rg on simple 2-atom dimer at equilibrium r = 2^(1/6)
    r_eq = 2.0 ** (1.0 / 6.0)
    dimer = np.array([[0.0, 0.0, 0.0], [r_eq, 0.0, 0.0]])
    obs = lj_energy_and_rg(dimer, box_size=None)
    assert obs["E_lj"] == pytest.approx(-1.0, abs=1e-12)
    assert obs["Rg"] == pytest.approx(0.5 * r_eq, abs=1e-12)

    multi = tmp_path / "multi.dat"
    multi.write_text(
        f"# name: dimer_eq\n0.0 0.0 0.0\n{r_eq} 0.0 0.0\n\n"
        "# name: dimer_stretched\n0.0 0.0 0.0\n1.5 0.0 0.0\n",
        encoding="utf-8",
    )
    df_m = load_cluster_minima(multi, c_size=2, box_size=None)
    assert list(df_m["name"]) == ["dimer_eq", "dimer_stretched"]
    assert float(df_m.iloc[0]["E_lj"]) == pytest.approx(-1.0, abs=1e-12)


def test_plot_thermalization_curves_sweeps_and_cutoff(tmp_path: Path) -> None:
    rng = np.random.default_rng(12)
    runs = []
    for name, algo, mult in [("pt_100", "pt", 41), ("pins_d4", "pins_dual", 1)]:
        rd = tmp_path / name
        rd.mkdir()
        samples = []
        for s in range(3):
            n = 100
            sweeps = (np.arange(n) + 1) * 10
            time_0 = sweeps * 38.0
            df = pd.DataFrame({
                "time": (np.arange(n) + 1) * mult,
                "time_0": time_0,
                "E_0": -170.0 + 10.0 * np.exp(-sweeps / 150.0) + rng.normal(0.0, 0.3, n),
            })
            dat = rd / f"s{s}.dat"
            df.to_csv(dat, sep=";", index=False)
            samples.append({"filepath": str(dat), "seed": s})
        meta = {
            "model": "ljc",
            "algorithm": algo,
            "experiment": "equilibrium",
            "config": {
                "model": "ljc",
                "algorithm": algo,
                "experiment": "equilibrium",
                "data_format": {"delimiter": ";", "comment": "#"},
                "parameters": {"betas": [20.0], "c_size": 38},
            },
            "samples": samples,
        }
        (rd / "run_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        runs.append(load_run(rd))

    out_png = tmp_path / "therm_zoom.png"
    plot_thermalization_curves(runs, slots=[0], burn_in=0.2, start_frac=0.1, x_col="sweeps", out_path=out_png)
    assert out_png.exists() and out_png.stat().st_size > 0


def test_plot_individual_histograms_grid_4x10(tmp_path: Path) -> None:
    rng = np.random.default_rng(21)
    names = ["pt_005", "pt_100", "pins_f4", "pins_d4"]
    e_edges = np.linspace(-174.0, -167.0, 11)
    y_edges = np.linspace(1.54, 1.62, 11)
    hists = {}
    for nm in names:
        arr = rng.random((10, 10, 10))
        arr /= arr.sum(axis=(1, 2), keepdims=True)
        hists[nm] = arr
    out_png = tmp_path / "ind_4x10.png"
    plot_individual_histograms_grid(hists, names, e_edges, y_edges, e_ref_line=-173.928427, out_path=out_png)
    assert out_png.exists() and out_png.stat().st_size > 0
