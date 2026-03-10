"""
Backbone RMSD calculation and transition-state constraint checking utilities.

This module wraps the original `check_RMSD.py` and `verify_TS.py` scripts so that
filtering can be reused from both notebooks and command-line entry points.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from Bio.PDB import PDBParser, Superimposer
from Bio.PDB.Polypeptide import is_aa

from . import ts_modeler as ts


BACKBONE_ATOMS: Tuple[str, ...] = ("N", "CA", "C", "O")
ALLOWED_ALTLOCS: Tuple[str, ...] = (" ", "A")


def collect_matched_backbone_atoms(fixed_structure, moving_structure) -> Tuple[List, List]:
    fixed_model = fixed_structure[0]
    moving_model = moving_structure[0]

    fixed_atoms: List = []
    moving_atoms: List = []

    fixed_chains = {c.id: c for c in fixed_model.get_chains()}
    moving_chains = {c.id: c for c in moving_model.get_chains()}

    for chain_id in sorted(set(fixed_chains) & set(moving_chains)):
        fc = fixed_chains[chain_id]
        mc = moving_chains[chain_id]

        fixed_res = {}
        for r in fc.get_residues():
            if is_aa(r, standard=True):
                fixed_res[r.id] = r

        for r_m in mc.get_residues():
            if not is_aa(r_m, standard=True):
                continue
            r_f = fixed_res.get(r_m.id)
            if r_f is None:
                continue

            for aname in BACKBONE_ATOMS:
                if aname in r_f and aname in r_m:
                    a_f = r_f[aname]
                    a_m = r_m[aname]
                    if getattr(a_f, "altloc", " ") not in ALLOWED_ALTLOCS:
                        continue
                    if getattr(a_m, "altloc", " ") not in ALLOWED_ALTLOCS:
                        continue
                    fixed_atoms.append(a_f)
                    moving_atoms.append(a_m)

    return fixed_atoms, moving_atoms


def backbone_rmsd(fixed_pdb: Path, moving_pdb: Path) -> Optional[float]:
    parser = PDBParser(QUIET=True)
    try:
        fixed_struct = parser.get_structure("fixed", str(fixed_pdb))
        moving_struct = parser.get_structure("moving", str(moving_pdb))
    except Exception:
        return None

    fixed_atoms, moving_atoms = collect_matched_backbone_atoms(fixed_struct, moving_struct)
    if len(fixed_atoms) < 3:
        return None

    sup = Superimposer()
    sup.set_atoms(fixed_atoms, moving_atoms)
    return float(sup.rms)


def compute_rmsd_table(
    corrected_dir: Path,
    boltz_outputs_dir: Path,
    n_i: int = 1250,
    n_j: int = 8,
) -> Dict[str, float]:
    """
    Compute backbone RMSD for all (i, j) pairs where both corrected and predicted PDBs exist.
    """
    rmsd_map: Dict[str, float] = {}
    for i in range(n_i):
        for j in range(n_j):
            sample = f"LinB_TS_Input_LinB_{i}_model_{j}"
            corr = corrected_dir / f"{sample}.pdb"
            pred = (
                boltz_outputs_dir
                / f"boltz_results_{sample}"
                / "predictions"
                / sample
                / f"{sample}_model_0.pdb"
            )
            if not corr.is_file() or not pred.is_file():
                continue

            value = backbone_rmsd(corr, pred)
            if value is not None:
                rmsd_map[sample] = value

    return rmsd_map


def write_rmsd_csv(rmsd_map: Dict[str, float], out_csv: Path) -> None:
    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Sample", "RMSD"])
        for sample, value in sorted(rmsd_map.items()):
            writer.writerow([sample, f"{value:.4f}"])


def load_rmsd_map(csv_path: Path) -> Dict[str, float]:
    rmsd_map: Dict[str, float] = {}
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if "Sample" not in reader.fieldnames or "RMSD" not in reader.fieldnames:
            raise ValueError("RMSD CSV must contain 'Sample' and 'RMSD' columns.")
        for row in reader:
            s = (row.get("Sample") or "").strip()
            v = (row.get("RMSD") or "").strip()
            if not s or not v:
                continue
            try:
                rmsd_map[s] = float(v)
            except ValueError:
                continue
    return rmsd_map


def parse_chain_res(token: str) -> Optional[Tuple[str, int]]:
    import re

    m = re.match(r"^([A-Za-z])(\d+)$", token.strip())
    if not m:
        return None
    return m.group(1), int(m.group(2))


def filter_by_ts_constraints(
    rmsd_map: Dict[str, float],
    rmsd_cutoff: float,
    linb_outputs_dir: Path,
    boltz_outputs_dir: Path,
    out_csv: Path,
    dist_tol: float = 0.2,
    angle_tol: float = 5.0,
    target_od1_c2: float = 1.80,
    target_angle: float = 176.5,
    target_asn_br1: float = 3.60,
    target_trp_br1: float = 3.70,
    dbe_dihedral: float = -91.98,
    clash_cutoff: float = 2.0,
    clash_weight: float = 0.1,
    n_restarts: int = 12,
    seed: int = 1,
    n_i: int = 1250,
    n_j: int = 8,
) -> None:
    """
    Apply the DBE transition-state placement filter (from `verify_ts.py`) to
    Boltz predictions whose backbone RMSD is below `rmsd_cutoff`.
    """
    from .verify_ts import place_dbe_and_measure, find_mapped_token  # type: ignore

    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Sample", "Attack Angle", "Attack Distance", "NE1 Distance", "ND2 Distance", "Pass?"])

        write_counter = 0
        for i in range(n_i):
            for j in range(n_j):
                sample = f"LinB_TS_Input_LinB_{i}_model_{j}"
                rmsd = rmsd_map.get(sample)
                if rmsd is None or rmsd >= rmsd_cutoff:
                    continue

                pdb_path = (
                    boltz_outputs_dir
                    / f"boltz_results_{sample}"
                    / "predictions"
                    / sample
                    / f"{sample}_model_0.pdb"
                )
                json_path = linb_outputs_dir / f"LinB_TS_Input_LinB_unfixed_{i}_model_{j}.json"
                if not pdb_path.is_file() or not json_path.is_file():
                    continue

                try:
                    jd = json.loads(json_path.read_text())
                    diff_map = jd.get("diffused_index_map", {}) or {}
                except Exception:
                    continue

                asp_tok = find_mapped_token(diff_map, 108)
                asn_tok = find_mapped_token(diff_map, 38)
                trp_tok = find_mapped_token(diff_map, 109)
                if not asp_tok or not asn_tok or not trp_tok:
                    continue

                asp_parsed = parse_chain_res(asp_tok)
                asn_parsed = parse_chain_res(asn_tok)
                trp_parsed = parse_chain_res(trp_tok)
                if asp_parsed is None or asn_parsed is None or trp_parsed is None:
                    continue

                asp_chain, asp_res = asp_parsed
                asn_chain, asn_res = asn_parsed
                trp_chain, trp_res = trp_parsed

                measured = place_dbe_and_measure(
                    pdb_path,
                    asp_chain,
                    asp_res,
                    asn_chain,
                    asn_res,
                    trp_chain,
                    trp_res,
                    target_od1_c2=target_od1_c2,
                    target_angle=target_angle,
                    target_asn_br1=target_asn_br1,
                    target_trp_br1=target_trp_br1,
                    dbe_dihedral=dbe_dihedral,
                    clash_cutoff=clash_cutoff,
                    clash_weight=clash_weight,
                    n_restarts=n_restarts,
                    seed=seed,
                )
                if measured is None:
                    continue

                attack_angle, attack_distance, ne1_distance, nd2_distance = measured
                passed = (
                    abs(attack_distance - target_od1_c2) <= dist_tol
                    and abs(ne1_distance - target_trp_br1) <= dist_tol
                    and abs(nd2_distance - target_asn_br1) <= dist_tol
                    and abs(attack_angle - target_angle) <= angle_tol
                )

                w.writerow(
                    [
                        sample,
                        f"{attack_angle:.2f}",
                        f"{attack_distance:.3f}",
                        f"{ne1_distance:.3f}",
                        f"{nd2_distance:.3f}",
                        str(bool(passed)),
                    ]
                )

                write_counter += 1
                if write_counter % 10 == 0:
                    f.flush()

