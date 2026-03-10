#!/usr/bin/env python3
"""
filter_and_plot.py

Entry-point for the final analysis stage:
  1. Compute backbone RMSD between Boltz predictions and reference PDBs.
  2. Apply the DBE transition-state geometric filter.
  3. Optionally generate simple plots summarizing the results.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from analysis.rmsd_filter import (
    compute_rmsd_table,
    filter_by_ts_constraints,
    load_rmsd_map,
    write_rmsd_csv,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Filter Boltz predictions by RMSD and TS constraints, then plot.")
    ap.add_argument(
        "--corrected-pdb-dir",
        type=Path,
        required=True,
        help="Directory containing corrected backbone reference PDBs (e.g. PDB_corrected/).",
    )
    ap.add_argument(
        "--boltz-outputs-dir",
        type=Path,
        default=Path("./boltz_outputs"),
        help="Root directory containing Boltz prediction outputs (default: ./boltz_outputs).",
    )
    ap.add_argument(
        "--linb-outputs-dir",
        type=Path,
        default=Path("./LinB_outputs"),
        help="Directory containing RFD3 JSON metadata files (default: ./LinB_outputs).",
    )
    ap.add_argument(
        "--rmsd-csv",
        type=Path,
        default=Path("RMSD_values.csv"),
        help="Output CSV for backbone RMSD values (default: RMSD_values.csv).",
    )
    ap.add_argument(
        "--constraints-csv",
        type=Path,
        default=Path("DBE_constraint_results.csv"),
        help="Output CSV for TS placement metrics and pass/fail labels (default: DBE_constraint_results.csv).",
    )
    ap.add_argument(
        "--rmsd-cutoff",
        type=float,
        default=2.0,
        help="Maximum allowed backbone RMSD (Å) for TS filtering (default: 2.0).",
    )
    ap.add_argument(
        "--make-plots",
        action="store_true",
        help="If set, generate simple histograms of RMSD and TS metric distributions.",
    )
    ap.add_argument(
        "--plots-dir",
        type=Path,
        default=Path("plots"),
        help="Directory where plots will be saved if --make-plots is given (default: plots/).",
    )
    return ap.parse_args()


def make_plots(rmsd_csv: Path, constraints_csv: Path, plots_dir: Path) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)

    rmsd_df = pd.read_csv(rmsd_csv)
    if not rmsd_df.empty:
        plt.figure(figsize=(6, 4))
        rmsd_df["RMSD"].hist(bins=50)
        plt.xlabel("Backbone RMSD (Å)")
        plt.ylabel("Count")
        plt.title("Distribution of Boltz backbone RMSD")
        plt.tight_layout()
        plt.savefig(plots_dir / "rmsd_histogram.png", dpi=200)
        plt.close()

    constraints_df = pd.read_csv(constraints_csv)
    if not constraints_df.empty:
        plt.figure(figsize=(6, 4))
        constraints_df["Attack Distance"].astype(float).hist(bins=50)
        plt.xlabel("Asp(OD1)–C2 distance (Å)")
        plt.ylabel("Count")
        plt.title("Distribution of attack distances for passing samples")
        plt.tight_layout()
        plt.savefig(plots_dir / "attack_distance_histogram.png", dpi=200)
        plt.close()


def main() -> None:
    args = parse_args()

    # 1. RMSD computation
    rmsd_map = compute_rmsd_table(
        corrected_dir=args.corrected_pdb_dir,
        boltz_outputs_dir=args.boltz_outputs_dir,
    )
    write_rmsd_csv(rmsd_map, args.rmsd_csv)

    # 2. TS constraint filtering (uses DBE placement from verify_TS helpers)
    filter_by_ts_constraints(
        rmsd_map=rmsd_map,
        rmsd_cutoff=args.rmsd_cutoff,
        linb_outputs_dir=args.linb_outputs_dir,
        boltz_outputs_dir=args.boltz_outputs_dir,
        out_csv=args.constraints_csv,
    )

    # 3. Optional plots
    if args.make_plots:
        make_plots(args.rmsd_csv, args.constraints_csv, args.plots_dir)


if __name__ == "__main__":
    main()

