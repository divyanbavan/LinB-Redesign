#!/usr/bin/env python3
"""
run_ligandmpnn.py

Entry-point for the LigandMPNN stage of the pipeline.

This script wraps the reusable functions in `src/ligandmpnn/batch.py` and
exposes a clean CLI for benchtop users to redesign sequences on RFD3
backbones using LigandMPNN.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from ligandmpnn.batch import DesignIndexRange, batch_run_ligandmpnn


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run LigandMPNN across a grid of RFD3 backbone designs."
    )
    ap.add_argument(
        "--ligandmpnn-script",
        type=Path,
        required=True,
        help="Path to the LigandMPNN run script (e.g. LigandMPNN/examples/run.py).",
    )
    ap.add_argument(
        "--base-dir",
        type=Path,
        default=Path("."),
        help="Base directory containing LinB_outputs/ and PDB/ (default: current directory).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./LigandMPNN_outputs"),
        help="Directory to write LigandMPNN outputs (default: ./LigandMPNN_outputs).",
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
        "--seed",
        type=int,
        default=12345,
        help="Random seed passed to LigandMPNN (default: 12345).",
    )
    ap.add_argument(
        "--python-executable",
        default="python",
        help="Python executable used to invoke LigandMPNN (default: 'python').",
    )
    ap.add_argument(
        "--extra-arg",
        dest="extra_args",
        action="append",
        default=None,
        help="Additional arguments forwarded to the LigandMPNN script (can be repeated).",
    )
    ap.add_argument(
        "--stop-on-error",
        action="store_true",
        help="If set, abort on the first LigandMPNN failure (default: continue on error).",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    index_range = DesignIndexRange(start=args.start, end=args.end, models=args.models)
    extra_args: Sequence[str] | None = args.extra_args

    batch_run_ligandmpnn(
        ligandmpnn_script=args.ligandmpnn_script,
        index_range=index_range,
        base_dir=args.base_dir,
        out_dir=args.out_dir,
        seed=args.seed,
        extra_args=extra_args,
        python_executable=args.python_executable,
        continue_on_error=not args.stop_on_error,
    )


if __name__ == "__main__":
    main()

