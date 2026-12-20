"""Command-line interface for mc_analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

from mc_analysis.compare import compare_runs
from mc_analysis.io import load_run
from mc_analysis.re_metrics import round_trip_summary
from mc_analysis.relaxation import periodic_mean_std_err
from mc_analysis.plots import plot_relaxation_curves
from mc_analysis.thermo import compute_thermodynamics


def main() -> int:
    parser = argparse.ArgumentParser(prog="mc-analyze", description="Analyze replica-exchange MC runs.")
    sub = parser.add_subparsers(dest="command", required=True)

    sp_sum = sub.add_parser("summary", help="Print thermodynamic & mixing summary for a single run.")
    sp_sum.add_argument("run", help="Run directory (with run_meta.json) or legacy JSON path")
    sp_sum.add_argument("--data-dir", default=None, help="Data dir for legacy JSON configs")
    sp_sum.add_argument("--burn-in", type=float, default=0.2)

    sp_cmp = sub.add_parser("compare", help="Compare multiple standalone C++ runs and generate plots.")
    sp_cmp.add_argument("runs", nargs="+", help="Run directories (or legacy JSON paths)")
    sp_cmp.add_argument("--burn-in", type=float, default=0.2)
    sp_cmp.add_argument("--out", default="reports/comparison", help="Output report directory")

    sp_rel = sub.add_parser("relaxation", help="Plot periodic relaxation curves for a relaxation run.")
    sp_rel.add_argument("run", help="Run directory")
    sp_rel.add_argument("--period", type=int, required=True, help="Samples per cycle")
    sp_rel.add_argument("--slot", type=int, default=0)
    sp_rel.add_argument("--out", default="reports/relaxation.png")

    args = parser.parse_args()

    if args.command == "summary":
        run = load_run(args.run, data_dir=args.data_dir)
        df = compute_thermodynamics(run, burn_in=args.burn_in)
        print(df.to_string(index=False))
        rt = round_trip_summary(run)
        if not rt.empty:
            print("\nRound trips:")
            print(rt.to_string(index=False))
        return 0

    if args.command == "compare":
        runs = [load_run(p) for p in args.runs]
        res = compare_runs(runs, burn_in=args.burn_in, out_dir=Path(args.out))
        print(res["thermo"].to_string(index=False))
        if not res["round_trips"].empty:
            print("\nRound trips:")
            print(res["round_trips"].to_string(index=False))
        print(f"\nSaved report -> {args.out}")
        return 0

    if args.command == "relaxation":
        run = load_run(args.run)
        ts = run.combined(burn_in=0.0)[f"E_{args.slot}"].to_numpy()
        mean, _, err = periodic_mean_std_err(ts, args.period)
        plot_relaxation_curves({f"{run.name} slot {args.slot}": (mean, err)}, out_path=args.out)
        print(f"Saved relaxation plot -> {args.out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
