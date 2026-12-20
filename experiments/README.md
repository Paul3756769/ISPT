# Experiments

Each subfolder is a **self-contained experiment** with two Python scripts and an analysis notebook:

- **`setup.py`** — generates all JSON parameter files into `<exp>/configs/` (including beta ladders and per-replica `step_sizes`).
- **`run.py`** — compiles (or reuses cached specialized binaries under `build/bin/` via `scripts/run_experiment.py`) and runs each C++23 executable, saving raw `.dat` data and `run_meta.json` manifests into `<exp>/data/`.
- **`analysis.ipynb`** — thin Jupyter notebook backed by `mc_analysis` that loads `<exp>/data/`, displays summary tables, renders inline plots (including log-scale 2D phase-space heatmaps), and writes CSVs/PNGs into `<exp>/results/`.

Generated `configs/`, `data/`, and `results/` folders are gitignored; only the reproducible scripts are tracked.

## Included Experiments

| Folder | Model & Algorithms | Purpose |
| :--- | :--- | :--- |
| `01_ljc4_validation/` | $\text{LJ}_4$ (`PT`, `PINS-F2`, `PINS-D2`, `PINS-D3`) | Validate energies against literature reference values ($k_B T \in [0.05, 0.10]$). |
| `02_ljc13_relaxation/` | $\text{LJ}_{13}$ (`Metropolis`, `PT 0.5%`, `PT 100%`, `PINS-F3`, `Full ISPT`) | Reproduce thesis Sec. 4.2 periodic cooling/heating relaxation experiment (Simpson 1/3 integrals & Welch t-tests). |
| `03_ljc38_benchmark/` | $\text{LJ}_{38}$, 42 replicas (`PT`, `PINS-D4`) | Equilibrium benchmark with per-replica `step_sizes` comparing $\langle E \rangle$, $C_v$, round trips, and log-scale $(E, R_g)$ density. |
| `04_potts2d_q10/` | 2D $Q=10$ Potts, $L=16$, 12 replicas (`PT`, `PINS-D4`) | Model-agnostic first-order phase-transition benchmark around $T_c \approx 0.7012$. |
| `05_ljc38_phase_space_wham/` | $\text{LJ}_{38}$, 42 replicas (`PT 0.05`, `PT 1.0`, `PINS-F4`, `PINS-D4`) $\times$ 10 runs | Per-run WHAM reweighting + 4$\times$4 FDR-masked significant-difference heatmaps (strict 5-vs-5 and hybrid 10-vs-10 off-diagonal / 5-vs-5 diagonal). |
| `06_ljc38_smart_mc_wham/` | $\text{LJ}_{38}$ **Smart MC (RDF 1978)**, 42 replicas (`PT 0.05`, `PT 1.0`, `PINS-F4`, `PINS-D4`) $\times$ 10 runs | Repeats Experiment 05 using collective Brownian Smart MC (`LJC_SmartMC`) with calibrated per-replica `As`, acceptance diagnostic, WHAM, Wales minima overlay, and both 4$\times$4 matrices. |

## Typical Workflow

Run from the repository root (or from inside any experiment folder):

```bash
# Quick end-to-end verification (seconds)
.venv/bin/python experiments/03_ljc38_benchmark/setup.py
.venv/bin/python experiments/03_ljc38_benchmark/run.py --quick --threads 4 --analyze

# Full production run
.venv/bin/python experiments/03_ljc38_benchmark/run.py --samples 3 --threads 8 --analyze
```

To create a new experiment, copy any subfolder, adjust `setup.py` / `run.py` / `analysis.ipynb`, and run the same commands (or open `analysis.ipynb` directly in Jupyter).
