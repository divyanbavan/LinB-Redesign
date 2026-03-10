"""
Batch utilities for running Boltz-2 prediction on LigandMPNN YAML inputs.

This factors the original `boltz_predict.py` script into a reusable module.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple


@dataclass
class BoltzIndexRange:
    """Loop ranges for Boltz prediction."""

    start: int = 0
    end: int = 1250
    models: Sequence[int] = tuple(range(8))

    def iter_indices(self) -> Iterable[Tuple[int, int]]:
        for i in range(self.start, self.end):
            for j in self.models:
                yield i, j


def find_yaml_file(yaml_dir: Path, base_name: str) -> Optional[Path]:
    """Return path to base_name.yaml or base_name.yml if found in yaml_dir, else None."""
    for ext in (".yaml", ".yml"):
        p = yaml_dir / f"{base_name}{ext}"
        if p.exists():
            return p
    return None


def build_basename(i: int, j: int, prefix: str = "LinB_TS_Input_LinB_unfixed") -> str:
    return f"{prefix}_{i}_model_{j}"


def run_boltz(
    boltz_exe: str,
    boltz_subcmd: str,
    yaml_path: Path,
    boltz_out_dir: Path,
    boltz_args: str = "--output_format pdb",
    dry_run: bool = False,
) -> None:
    """
    Build and run a `boltz predict`-style command.
    """
    boltz_cmd = [boltz_exe, boltz_subcmd]
    try:
        extra_args = shlex.split(boltz_args) if boltz_args else []
    except ValueError as e:
        raise ValueError(f"Failed to parse boltz_args: {e}") from e

    cmd = boltz_cmd + [str(yaml_path)] + extra_args + ["--out_dir", str(boltz_out_dir)]
    print("Boltz command:", " ".join(shlex.quote(x) for x in cmd))
    if dry_run:
        return

    os.makedirs(boltz_out_dir, exist_ok=True)
    subprocess.run(cmd, check=True)


def batch_run_boltz(
    yaml_dir: Path,
    boltz_out_dir: Path,
    index_range: BoltzIndexRange,
    prefix: str = "LinB_TS_Input_LinB_unfixed",
    boltz_exe: str = "boltz",
    boltz_subcmd: str = "predict",
    boltz_args: str = "--output_format pdb",
    dry_run: bool = False,
    continue_on_error: bool = True,
) -> None:
    """
    Batch-run Boltz-2 prediction over YAML files produced from LigandMPNN.
    """
    for i, j in index_range.iter_indices():
        basename = build_basename(i, j, prefix=prefix)
        yaml_path = find_yaml_file(yaml_dir, basename)
        if yaml_path is None:
            print(f"Skipping missing YAML (no .yaml/.yml): {yaml_dir / basename}")
            continue

        try:
            run_boltz(
                boltz_exe=boltz_exe,
                boltz_subcmd=boltz_subcmd,
                yaml_path=yaml_path,
                boltz_out_dir=boltz_out_dir,
                boltz_args=boltz_args,
                dry_run=dry_run,
            )
        except subprocess.CalledProcessError as exc:
            print(f"Boltz command failed for {yaml_path}: {exc}")
            if not continue_on_error:
                raise

