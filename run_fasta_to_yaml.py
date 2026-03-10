#!/usr/bin/env python3
"""
run_fasta_to_yaml.py

Run fasta_to_yaml.py across many inference outputs (i, j loops), similar
in style to the example script you provided.

Default behavior:
 - Looks for FASTA files named:
     LinB_TS_Input_LinB_unfixed_{i}_model_{j}.fasta
   (also accepts .fa)
 - Writes YAML files to --out-dir (created if necessary)
 - Appends overall_confidence rows to --csv (defaults to <out-dir>/overall_confidences.csv)

Usage:
  python3 run_fasta_to_yaml.py
  python3 run_fasta_to_yaml.py --start 0 --end 100 --models 0 1 2 --fasta-dir ../inference_outputs/LigandMPNN_outputs --out-dir ./yamls
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from typing import Iterable, Optional


DEFAULT_FASTA_DIR = "./LigandMPNN_outputs/seqs"
DEFAULT_OUT_DIR = "./yamls"
DEFAULT_I_END = 1250
DEFAULT_MODELS = list(range(8))


def find_fasta_file(fasta_dir: str, base_name: str) -> Optional[str]:
    """
    Look for base_name.fasta or base_name.fa in fasta_dir. Return full path if found, else None.
    """
    for ext in (".fasta", ".fa"):
        p = os.path.join(fasta_dir, base_name + ext)
        if os.path.exists(p):
            return p
    return None


def iter_pairs(i_start: int, i_end_exclusive: int, models: Iterable[int]):
    for i in range(i_start, i_end_exclusive):
        for j in models:
            yield i, j


def build_basename(i: int, j: int, prefix: str = "LinB_TS_Input_LinB") -> str:
    """
    Construct the base filename (without extension) for given i,j using the same
    style you used in the JSON/PDB script.
    """
    return f"{prefix}_{i}_model_{j}"


def run_fasta_to_yaml(fasta_script: str, fasta_path: str, out_dir: str, csv_path: str, overwrite_csv: bool):
    """
    Call fasta_to_yaml.py with the given args. Returns subprocess.CompletedProcess.
    """
    cmd = [
        sys.executable,  # ensures same python interpreter (likely python3)
        fasta_script,
        fasta_path,
        "--out-dir", out_dir,
        "--csv", csv_path,
    ]
    if overwrite_csv:
        cmd.append("--overwrite-csv")

    print("Running:", " ".join(cmd))
    return subprocess.run(cmd, check=True)


def parse_args():
    ap = argparse.ArgumentParser(description="Batch-run fasta_to_yaml.py over many inference outputs")
    ap.add_argument("--fasta-script", default="fasta_to_yaml.py",
                    help="Path to the fasta_to_yaml.py script to call (default: fasta_to_yaml.py in cwd)")
    ap.add_argument("--fasta-dir", default=DEFAULT_FASTA_DIR,
                    help=f"Directory containing FASTA files (default: {DEFAULT_FASTA_DIR})")
    ap.add_argument("--out-dir", "-o", default=DEFAULT_OUT_DIR,
                    help=f"Directory to write YAML files (default: {DEFAULT_OUT_DIR})")
    ap.add_argument("--csv", "-c", default=None,
                    help="CSV file path for overall_confidences (default: <out-dir>/overall_confidences.csv)")
    ap.add_argument("--start", type=int, default=0, help="Start index i (inclusive, default 0)")
    ap.add_argument("--end", type=int, default=DEFAULT_I_END, help=f"End index i (exclusive, default {DEFAULT_I_END})")
    ap.add_argument("--models", type=int, nargs="+", default=DEFAULT_MODELS,
                    help="Model indices to loop over (default 0 1 2 3 4 5 6 7)")
    ap.add_argument("--prefix", default="LinB_TS_Input_LinB",
                    help="Filename prefix for FASTA files (default 'LinB_TS_Input_LinB')")
    ap.add_argument("--dry-run", action="store_true", help="Print commands but don't execute them")
    ap.add_argument("--continue-on-error", action="store_true", help="Don't stop the whole run if one call fails")
    return ap.parse_args()


def main():
    args = parse_args()

    fasta_script = args.fasta_script
    if not os.path.isfile(fasta_script):
        print(f"ERROR: fasta script not found: {fasta_script}", file=sys.stderr)
        sys.exit(2)

    fasta_dir = args.fasta_dir
    out_dir = args.out_dir
    csv_path = args.csv or os.path.join(out_dir, "overall_confidences.csv")
    start_i = args.start
    end_i = args.end
    models = args.models
    prefix = args.prefix

    # Ensure output dir exists
    os.makedirs(out_dir, exist_ok=True)
    # Ensure CSV parent dir exists
    csv_parent = os.path.dirname(csv_path) or "."
    os.makedirs(csv_parent, exist_ok=True)

    # We'll overwrite the csv only once at the beginning so we get a header
    csv_overwritten = False

    for i, j in iter_pairs(start_i, end_i, models):
        basename = build_basename(i, j, prefix=prefix)
        fasta_path = find_fasta_file(fasta_dir, basename)

        if fasta_path is None:
            print(f"Skipping missing FASTA (no .fasta/.fa): {os.path.join(fasta_dir, basename)}")
            continue

        # For the first successful run, use overwrite to create CSV with header
        overwrite_csv = not csv_overwritten

        try:
            if args.dry_run:
                cmd = [sys.executable, fasta_script, fasta_path, "--out-dir", out_dir, "--csv", csv_path]
                if overwrite_csv:
                    cmd.append("--overwrite-csv")
                print("Dry-run cmd:", " ".join(cmd))
            else:
                run_fasta_to_yaml(fasta_script, fasta_path, out_dir, csv_path, overwrite_csv)
            # mark that csv has been created/overwritten so subsequent rows append
            csv_overwritten = True
        except subprocess.CalledProcessError as e:
            print(f"Command failed for {fasta_path}: {e}", file=sys.stderr)
            if not args.continue_on_error:
                raise
        except Exception as e:
            print(f"Unexpected error for {fasta_path}: {e}", file=sys.stderr)
            if not args.continue_on_error:
                raise

    print("Done.")


if __name__ == "__main__":
    main()