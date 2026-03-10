#!/usr/bin/env python3
"""
fasta_to_yaml.py

- Reads a FASTA file (LigandMPNN-like headers).
- Extracts the 2nd FASTA record's sequence and overall_confidence from its header.
- Writes a YAML file in the specified output directory, keeping the same basename as the input FASTA.
- Appends a row to a CSV containing (fasta_path, yaml_path, overall_confidence).

Usage:
    python fasta_to_yaml.py /path/to/input.fasta --out-dir /path/to/output_dir
    python fasta_to_yaml.py input.fasta --out-dir ./yamls --csv ./data/confidences.csv

Notes:
- If the CSV doesn't exist it will be created with a header.
- The script appends by default. Use --overwrite-csv to create/overwrite CSV instead.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from typing import List, Optional, Tuple

OVERALL_RE = re.compile(r"(?:^|,\s*)overall_confidence=([0-9]*\.?[0-9]+)")

def read_fasta_records(path: str) -> List[Tuple[str, str]]:
    """
    Returns list of (header, sequence) tuples. Header excludes the leading '>'.
    Sequence is concatenated with whitespace/newlines removed.
    """
    records: List[Tuple[str, str]] = []
    header: Optional[str] = None
    seq_chunks: List[str] = []

    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(seq_chunks).replace(" ", "")))
                header = line[1:].strip()
                seq_chunks = []
            else:
                if header is None:
                    raise ValueError("FASTA content begins with sequence data before any header '>' line.")
                seq_chunks.append(line.strip())

    if header is not None:
        records.append((header, "".join(seq_chunks).replace(" ", "")))

    return records


def extract_overall_confidence(header: str) -> Optional[float]:
    """
    Extract overall_confidence from header string, return as float or None.
    """
    m = OVERALL_RE.search(header)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def write_yaml_file(out_dir: str, fasta_path: str, sequence: str) -> str:
    """
    Writes YAML to out_dir with same base name as fasta_path but .yaml extension.
    Returns path to the YAML file.
    """
    base = os.path.splitext(os.path.basename(fasta_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, base + ".yaml")

    yaml_text = (
        "version: 1\n"
        "sequences:\n"
        "  - protein:\n"
        "      id: A\n"
        f"      sequence: {sequence}\n"
        "      msa: empty"
    )

    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(yaml_text)

    return out_path


def append_confidence_csv(csv_path: str, fasta_path: str, yaml_path: str, overall_confidence: Optional[float], overwrite: bool = False) -> None:
    """
    Append a row to csv_path. If overwrite=True, write header and start fresh.
    Columns: fasta_path, yaml_path, overall_confidence
    """
    header = ["fasta_path", "yaml_path", "overall_confidence"]
    write_header = False

    if overwrite or not os.path.exists(csv_path):
        # ensure containing dir exists
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        write_header = True

    mode = "w" if overwrite else "a"
    with open(csv_path, mode, newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        if write_header:
            writer.writerow(header)
        # Write overall_confidence as blank if None
        writer.writerow([fasta_path, yaml_path, "" if overall_confidence is None else f"{overall_confidence:.6f}"])


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Extract 2nd FASTA sequence into YAML and log overall_confidence to a CSV")
    ap.add_argument("fasta_path", help="Path to the input FASTA file")
    ap.add_argument("--out-dir", "-o", required=True, help="Directory where the YAML file will be written (will be created if necessary)")
    ap.add_argument("--csv", "-c", default=None, help="Path to CSV file recording overall_confidence. Defaults to <out-dir>/overall_confidences.csv")
    ap.add_argument("--overwrite-csv", action="store_true", help="If set, overwrite CSV (create new) instead of appending")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    fasta_path = args.fasta_path
    out_dir = args.out_dir
    csv_path = args.csv or os.path.join(out_dir, "overall_confidences.csv")
    overwrite_csv = bool(args.overwrite_csv)

    if not os.path.isfile(fasta_path):
        print(f"ERROR: FASTA file not found: {fasta_path}", file=sys.stderr)
        return 2

    try:
        records = read_fasta_records(fasta_path)
    except Exception as e:
        print(f"ERROR while reading FASTA: {e}", file=sys.stderr)
        return 2

    if len(records) < 2:
        print("ERROR: FASTA must contain at least 2 records (the script extracts the 2nd record).", file=sys.stderr)
        return 2

    second_header, second_seq = records[1]
    overall = extract_overall_confidence(second_header)

    try:
        yaml_path = write_yaml_file(out_dir, fasta_path, second_seq)
    except Exception as e:
        print(f"ERROR writing YAML file: {e}", file=sys.stderr)
        return 2

    try:
        append_confidence_csv(csv_path, os.path.abspath(fasta_path), os.path.abspath(yaml_path), overall, overwrite=overwrite_csv)
    except Exception as e:
        print(f"ERROR writing CSV file: {e}", file=sys.stderr)
        return 2

    # Print summary
    print(f"Wrote YAML: {yaml_path}")
    if overall is None:
        print(f"No overall_confidence found in 2nd header; wrote blank value to CSV: {csv_path}")
    else:
        print(f"Recorded overall_confidence={overall:.6f} in CSV: {csv_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())