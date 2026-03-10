#!/usr/bin/env python3
"""
run_boltz_refolding.py

Entry-point for the Boltz-2 refolding stage of the pipeline.

This script wraps `src/boltz_refolding/batch.py` so users can predict
structures from LigandMPNN YAML files with a simple CLI.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from boltz_refolding.batch import BoltzIndexRange, batch_run_boltz


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Boltz-2 prediction over YAML inputs.")
    ap.add_argument(
        "--yaml-dir",
        type=Path,
        default=Path("./yamls"),
        help="Directory containing YAML files produced from LigandMPNN (default: ./yamls).",
    )
    ap.add_argument(
        "--boltz-out-dir",
        type=Path,
        default=Path("./boltz_outputs"),
        help="Directory where Boltz prediction outputs will be written (default: ./boltz_outputs).",
    )
    ap.add_argument(
        "--start",
        type=int,
        default=0,
        help="Start index i (inclusive, default 0).",
    )
    ap.add_argument(
        "--end",
        type=int,
        default=1250,
        help="End index i (exclusive, default 1250).",
    )
    ap.add_argument(
        "--models",
        type=int,
        nargs="+",
        default=list(range(8)),
        help="Model indices to loop over (default: 0 1 2 3 4 5 6 7).",
    )
    ap.add_argument(
        "--prefix",
        default="LinB_TS_Input_LinB_unfixed",
        help="Basename prefix for YAML files (default: 'LinB_TS_Input_LinB_unfixed').",
    )
    ap.add_argument(
        "--boltz-exe",
        default="boltz",
        help="Boltz executable (default: 'boltz' on PATH).",
    )
    ap.add_argument(
        "--boltz-subcmd",
        default="predict",
        help="Boltz subcommand (default: 'predict').",
    )
    ap.add_argument(
        "--boltz-args",
        default="--output_format pdb",
        help="Additional arguments to pass to Boltz (default: '--output_format pdb').",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands but do not execute them.",
    )
    ap.add_argument(
        "--stop-on-error",
        action="store_true",
        help="If set, abort on the first Boltz failure (default: continue on error).",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    index_range = BoltzIndexRange(start=args.start, end=args.end, models=args.models)

    batch_run_boltz(
        yaml_dir=args.yaml_dir,
        boltz_out_dir=args.boltz_out_dir,
        index_range=index_range,
        prefix=args.prefix,
        boltz_exe=args.boltz_exe,
        boltz_subcmd=args.boltz_subcmd,
        boltz_args=args.boltz_args,
        dry_run=bool(args.dry_run),
        continue_on_error=not args.stop_on_error,
    )


if __name__ == "__main__":
    main()

