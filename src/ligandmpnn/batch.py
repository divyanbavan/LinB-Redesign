"""
Batch utilities for running LigandMPNN on RFD3-generated backbones.

This module factors the original ad-hoc scripts into reusable functions that:
- iterate over (i, j) design indices
- locate JSON or PDB/FASTA inputs
- call the LigandMPNN entry point via subprocess
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple


@dataclass
class DesignIndexRange:
    """Convenience container for looping over design indices."""

    start: int = 0
    end: int = 1250
    models: Sequence[int] = tuple(range(8))

    def iter_indices(self) -> Iterable[Tuple[int, int]]:
        for i in range(self.start, self.end):
            for j in self.models:
                yield i, j


def extract_diffused_indices(json_path: Path) -> str:
    """
    Read a RFD3 JSON metadata file and return a space-separated string
    of the `diffused_index_map` values suitable for LigandMPNN `--fixed_residues`.
    """
    with json_path.open("r") as f:
        data = json.load(f)

    diffused_map = data.get("diffused_index_map", {})
    return " ".join(str(v) for v in diffused_map.values())


def build_default_paths(base_dir: Path, i: int, j: int) -> Tuple[Path, Path]:
    """
    Default path convention used in the original workflow.

    JSON metadata:
        LinB_outputs/LinB_TS_Input_LinB_unfixed_{i}_model_{j}.json
    PDB backbone:
        PDB/LinB_TS_Input_LinB_{i}_model_{j}.pdb
    """
    json_path = base_dir / "LinB_outputs" / f"LinB_TS_Input_LinB_unfixed_{i}_model_{j}.json"
    pdb_path = base_dir / "PDB" / f"LinB_TS_Input_LinB_{i}_model_{j}.pdb"
    return json_path, pdb_path


def run_ligandmpnn_for_design(
    ligandmpnn_script: Path,
    pdb_path: Path,
    json_path: Path,
    out_dir: Path,
    seed: int = 12345,
    extra_args: Optional[Sequence[str]] = None,
    python_executable: str = "python",
) -> None:
    """
    Run LigandMPNN for a single (PDB, JSON) pair.

    Parameters
    ----------
    ligandmpnn_script:
        Path to the LigandMPNN `run.py` (or equivalent) script.
    pdb_path:
        Input backbone structure.
    json_path:
        RFD3 metadata JSON with `diffused_index_map`.
    out_dir:
        Directory to write LigandMPNN outputs into.
    seed:
        Random seed for LigandMPNN.
    extra_args:
        Any additional CLI flags to forward to the LigandMPNN script.
    python_executable:
        Python executable to use (default: `python` on PATH).
    """
    fixed_res = extract_diffused_indices(json_path)
    cmd: List[str] = [
        python_executable,
        str(ligandmpnn_script),
        "--seed",
        str(seed),
        "--pdb_path",
        str(pdb_path),
        "--out_folder",
        str(out_dir),
        "--fixed_residues",
        fixed_res,
    ]
    if extra_args:
        cmd.extend(extra_args)

    os.makedirs(out_dir, exist_ok=True)
    print("Running LigandMPNN:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def batch_run_ligandmpnn(
    ligandmpnn_script: Path,
    index_range: DesignIndexRange,
    base_dir: Path,
    out_dir: Path,
    seed: int = 12345,
    extra_args: Optional[Sequence[str]] = None,
    python_executable: str = "python",
    continue_on_error: bool = True,
) -> None:
    """
    Batch-run LigandMPNN over a grid of (i, j) indices.

    This mirrors the original `run_ligandmpnn.py` script but is importable and configurable.
    """
    for i, j in index_range.iter_indices():
        json_path, pdb_path = build_default_paths(base_dir, i, j)
        if not json_path.exists() or not pdb_path.exists():
            print(f"Skipping missing files for i={i}, j={j}")
            continue

        try:
            run_ligandmpnn_for_design(
                ligandmpnn_script=ligandmpnn_script,
                pdb_path=pdb_path,
                json_path=json_path,
                out_dir=out_dir,
                seed=seed,
                extra_args=extra_args,
                python_executable=python_executable,
            )
        except subprocess.CalledProcessError as exc:
            print(f"LigandMPNN failed for i={i}, j={j}: {exc}")
            if not continue_on_error:
                raise

