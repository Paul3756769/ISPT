# Infinite-Swapping Parallel Tempering

Replica-exchange Monte Carlo Simulation harness built for my BSc physics thesis at Leipzig University (*Infinite-Swapping Parallel Tempering on Lennard-Jones Clusters*, 2025), and experiment logs conducted with it.

## Quickstart

### 1. Python environment

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e analysis
```

### 2. Generate configs & run cached C++23 simulations

```bash
# Generate a 42-replica LJC-38 PINS-D config with per-replica step_sizes
.venv/bin/python scripts/run_experiment.py gen-config \
  --out configs/ljc38_pinsd_custom.json \
  --model ljc --algo pins_dual --experiment equilibrium \
  --dim 3 --c-size 38 --n-replicas 42 --block-size 4 --moves-per-update 38 \
  --beta-max 20.0 --beta-min 3.125 --ladder geometric \
  --box-size 2.65 --step-size-cold 0.02 --step-size-hot 0.12 \
  --n-measurements 2000 --updates-per-measurement 10 --seed 42

# Compile (or reuse cached) binary and run
.venv/bin/python scripts/run_experiment.py run configs/ljc38_equilibrium_pinsd.json
.venv/bin/python scripts/run_experiment.py run configs/ljc38_equilibrium_pt.json
.venv/bin/python scripts/run_experiment.py run configs/potts2d_q10_pinsd.json
```

### 3. Reproducible Experiment Folders (`experiments/`)

Each subfolder under `experiments/` contains `setup.py` (generates JSON configs), `run.py` (compiles/caches & runs the C++23 binaries), and `analysis.ipynb` (Jupyter notebook backed by `mc_analysis` with inline tables and plots):

| Experiment | Description |
| :--- | :--- |
| `experiments/01_ljc4_validation/` | Validates `PT`, `PINS-F2`, `PINS-D2`, and `PINS-D3` against published $\text{LJ}_4$ reference energies. |
| `experiments/02_ljc13_relaxation/` | Reproduces thesis Sec. 4.2 periodic cooling/heating relaxation (`Metropolis`, `PT 0.5%`, `PT 100%`, `PINS-F3`, `Full ISPT`). |
| `experiments/03_ljc38_benchmark/` | 42-replica $\text{LJ}_{38}$ equilibrium benchmark (`PT` vs. `PINS-D4`) with per-replica `step_sizes`. |
| `experiments/04_potts2d_q10/` | 2D $Q=10$ Potts first-order transition benchmark (`PT` vs. `PINS-D4`). |
| `experiments/05_ljc38_phase_space_wham/` | 4 methods $\times$ 10 runs on $\text{LJ}_{38}$: per-run WHAM + 4$\times$4 significant-difference heatmaps (strict 5v5 and hybrid 10v10 off-diagonal). |
| `experiments/06_ljc38_smart_mc_wham/` | Repeats Experiment 05 using **Rossky–Doll–Friedman (1978) Smart Monte Carlo** (`LJC_SmartMC`) as the base sampler. |

```bash
# Example: quick end-to-end run + analysis
.venv/bin/python experiments/03_ljc38_benchmark/setup.py
.venv/bin/python experiments/03_ljc38_benchmark/run.py --quick --threads 4 --analyze
```

### 4. Analyze & compare runs manually

```bash
.venv/bin/python -m mc_analysis summary runs/<run_dir>
.venv/bin/python -m mc_analysis compare runs/<pt_dir> runs/<pinsd_dir> --out reports/ljc38
```

### 5. Tests

```bash
# C++ unit & physics validation tests
g++ -std=c++23 -O2 -Wall -Wextra -fopenmp -Icpp/include cpp/tests/run_tests.cpp cpp/src/io/json_tools.cpp cpp/src/io/data_reader.cpp -o build/sim_tests && ./build/sim_tests
g++ -std=c++23 -O3 -fopenmp -Icpp/include cpp/tests/run_lj4_validation.cpp cpp/src/io/json_tools.cpp cpp/src/io/data_reader.cpp -o build/lj4_validation && ./build/lj4_validation

# Python analysis library tests
.venv/bin/pytest analysis/tests
```
