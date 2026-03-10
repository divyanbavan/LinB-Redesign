"""
verify_ts: DBE placement and transition-state geometry checks for Boltz outputs.

Refactored from the original top-level verify_TS.py so it can live under
src/analysis and be imported as `analysis.verify_ts`.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from . import ts_modeler as ts


N_I = 1250  # i = 0..1249
N_J = 8  # j = 0..7


def load_rmsd_map(csv_path: Path) -> Dict[str, float]:
    rmsd_map: Dict[str, float] = {}
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if "Sample" not in reader.fieldnames or "RMSD" not in reader.fieldnames:
            raise ValueError("RMSD_values.csv must contain 'Sample' and 'RMSD' columns.")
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
    """
    Parse strings like 'A124' into (chain='A', resseq=124).
    """
    m = re.match(r"^([A-Za-z])(\d+)$", token.strip())
    if not m:
        return None
    return m.group(1), int(m.group(2))


def find_mapped_token(diffused_index_map: Dict[str, str], resnum: int) -> Optional[str]:
    """
    Robustly find mapping for residue number regardless of chain letter in the key.
    Prefers exact key 'A{resnum}' if present; otherwise any key ending with that resnum.
    """
    exact = f"A{resnum}"
    if exact in diffused_index_map:
        return diffused_index_map[exact]
    suffix = str(resnum)
    for k, v in diffused_index_map.items():
        if k[1:] == suffix:
            return v
    return None


def try_select(atoms, chain: Optional[str], resseq: int, atom: str, resname: str) -> Optional[np.ndarray]:
    """
    Try to select atom with chain restriction first; if that fails, retry with chain=None.
    """
    try:
        return ts.select_atom_coord(atoms, resseq, atom, resname=resname, chain=chain)
    except Exception:
        try:
            return ts.select_atom_coord(atoms, resseq, atom, resname=resname, chain=None)
        except Exception:
            return None


def place_dbe_and_measure(
    pdb_path: Path,
    asp_chain: Optional[str],
    asp_res: int,
    asn_chain: Optional[str],
    asn_res: int,
    trp_chain: Optional[str],
    trp_res: int,
    *,
    target_od1_c2: float,
    target_angle: float,
    target_asn_br1: float,
    target_trp_br1: float,
    dbe_dihedral: float,
    clash_cutoff: float,
    clash_weight: float,
    n_restarts: int,
    seed: int,
) -> Optional[Tuple[float, float, float, float]]:
    """
    Returns (attack_angle_deg, attack_distance_A, ne1_distance_A, nd2_distance_A)
    or None on failure.
    """
    try:
        pdb_lines = pdb_path.read_text().splitlines(True)
    except Exception:
        return None

    atoms = ts.parse_pdb_atoms(pdb_lines)

    asp = try_select(atoms, asp_chain, asp_res, "OD1", "ASP")
    asn = try_select(atoms, asn_chain, asn_res, "ND2", "ASN")
    trp = try_select(atoms, trp_chain, trp_res, "NE1", "TRP")
    if asp is None or asn is None or trp is None:
        return None

    # Build DBE TS-like conformer
    mol, amap = ts.generate_dbe_ts_conformer(dihedral_deg=dbe_dihedral, seed=seed)
    coords0 = ts.mol_coords(mol)

    idx_br1 = amap["BR1"]
    idx_c2 = amap["C2"]

    # Initial guess: align DBE C2->Br1 vector along "reaction direction" v
    v = (asn + trp) / 2.0 - asp
    if np.linalg.norm(v) < 1e-8:
        v = np.array([1.0, 0.0, 0.0])
    v = v / np.linalg.norm(v)

    c2_target = asp + v * float(target_od1_c2)

    v0 = coords0[idx_br1] - coords0[idx_c2]
    R0 = ts.rotation_align_vectors(v0, v)
    coords_rot = R0.apply(coords0)
    t0 = c2_target - coords_rot[idx_c2]

    # Clash KD-tree
    try:
        kdt = ts.build_kdtree_for_clashes(atoms, exclude_h=True)
    except Exception:
        return None

    rng = np.random.default_rng(seed)

    # Objective weights (same scale choices as TS_modeler.py)
    sig_d = 0.15
    sig_ang = 2.0
    w_od1 = 1.0 / (sig_d**2)
    w_asn = 1.0 / (sig_d**2)
    w_trp = 1.0 / (sig_d**2)
    w_ang = 1.0 / (sig_ang**2)

    def objective(x: np.ndarray) -> float:
        rotvec = x[0:3]
        dt = x[3:6]
        R = Rotation.from_rotvec(rotvec) * R0
        coords = R.apply(coords0) + (t0 + dt)

        br1 = coords[idx_br1]
        c2 = coords[idx_c2]

        d_od1 = np.linalg.norm(c2 - asp)
        d_asn = np.linalg.norm(br1 - asn)
        d_trp = np.linalg.norm(br1 - trp)
        ang = ts.angle_deg(asp, c2, br1)

        e = 0.0
        e += w_od1 * (d_od1 - target_od1_c2) ** 2
        e += w_asn * (d_asn - target_asn_br1) ** 2
        e += w_trp * (d_trp - target_trp_br1) ** 2
        e += w_ang * (ang - target_angle) ** 2

        if clash_weight > 0:
            for ai in range(coords.shape[0]):
                if mol.GetAtomWithIdx(ai).GetSymbol().upper() == "H":
                    continue
                neighbors = kdt.query_ball_point(coords[ai], r=clash_cutoff)
                if not neighbors:
                    continue
                dists, _ = kdt.query(
                    coords[ai],
                    k=min(8, len(neighbors)),
                    distance_upper_bound=clash_cutoff,
                )
                dists = np.atleast_1d(dists)
                for d in dists:
                    if not np.isfinite(d):
                        continue
                    if d < clash_cutoff:
                        e += clash_weight * (clash_cutoff - d) ** 2
        return float(e)

    # Optimization with restarts
    best_x = None
    best_val = float("inf")

    starts = [np.zeros(6, dtype=float)]
    for _ in range(max(0, n_restarts - 1)):
        rv = rng.normal(0.0, 0.5, size=3)  # radians
        dt = rng.normal(0.0, 1.0, size=3)  # Å
        starts.append(np.concatenate([rv, dt]).astype(float))

    for x0 in starts:
        try:
            res = minimize(
                objective,
                x0,
                method="Powell",
                options={"maxiter": 2000, "ftol": 1e-6, "xtol": 1e-6},
            )
        except Exception:
            continue
        if float(res.fun) < best_val:
            best_val = float(res.fun)
            best_x = np.array(res.x, dtype=float)

    if best_x is None:
        return None

    R = Rotation.from_rotvec(best_x[0:3]) * R0
    coords_final = R.apply(coords0) + (t0 + best_x[3:6])

    br1 = coords_final[idx_br1]
    c2 = coords_final[idx_c2]

    attack_distance = float(np.linalg.norm(c2 - asp))
    nd2_distance = float(np.linalg.norm(br1 - asn))  # Asn ND2 ... Br1
    ne1_distance = float(np.linalg.norm(br1 - trp))  # Trp NE1 ... Br1
    attack_angle = float(ts.angle_deg(asp, c2, br1))

    return attack_angle, attack_distance, ne1_distance, nd2_distance


def _cli_main() -> None:
    """
    Preserve the original script-style entry point for command-line usage.
    """
    ap = argparse.ArgumentParser(
        description="Check TS_modeler DBE constraint satisfaction for predicted structures with RMSD < 2 Å."
    )
    ap.add_argument("--rmsd_csv", default="RMSD_values.csv")
    ap.add_argument("--out_csv", default="DBE_constraint_results.csv")
    ap.add_argument("--rmsd_cutoff", type=float, default=2.0)

    # Pass/fail tolerances
    ap.add_argument("--dist_tol", type=float, default=0.2)
    ap.add_argument("--angle_tol", type=float, default=5.0)

    # TS targets (defaults match TS_modeler.py)
    ap.add_argument("--target_od1_c2", type=float, default=1.80)
    ap.add_argument("--target_angle", type=float, default=176.5)
    ap.add_argument("--target_asn_br1", type=float, default=3.60)
    ap.add_argument("--target_trp_br1", type=float, default=3.70)
    ap.add_argument("--dbe_dihedral", type=float, default=-91.98)

    # Optimization/clash settings
    ap.add_argument("--clash_cutoff", type=float, default=2.0)
    ap.add_argument("--clash_weight", type=float, default=0.1)
    ap.add_argument("--n_restarts", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)

    args = ap.parse_args()

    rmsd_path = Path(args.rmsd_csv)
    if not rmsd_path.is_file():
        raise FileNotFoundError(f"Missing {args.rmsd_csv} in the working directory.")

    rmsd_map = load_rmsd_map(rmsd_path)

    out_path = Path(args.out_csv)

    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Sample",
                "Attack Angle",
                "Attack Distance",
                "NE1 Distance",
                "ND2 Distance",
                "Pass?",
            ]
        )

        write_counter = 0

        for i in range(N_I):
            for j in range(N_J):
                sample = f"LinB_TS_Input_LinB_{i}_model_{j}"
                rmsd = rmsd_map.get(sample)
                if rmsd is None or rmsd >= args.rmsd_cutoff:
                    continue

                pdb_path = Path(
                    f"boltz_outputs/boltz_results_{sample}/predictions/{sample}/{sample}_model_0.pdb"
                )
                json_path = Path(
                    f"LinB_outputs/LinB_TS_Input_LinB_unfixed_{i}_model_{j}.json"
                )

                if not pdb_path.is_file() or not json_path.is_file():
                    continue

                try:
                    jd = json.loads(json_path.read_text())
                    diff_map = jd.get("diffused_index_map", {}) or {}
                except Exception:
                    continue

                print(f"Checking model {i} sample {j}")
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
                    target_od1_c2=args.target_od1_c2,
                    target_angle=args.target_angle,
                    target_asn_br1=args.target_asn_br1,
                    target_trp_br1=args.target_trp_br1,
                    dbe_dihedral=args.dbe_dihedral,
                    clash_cutoff=args.clash_cutoff,
                    clash_weight=args.clash_weight,
                    n_restarts=args.n_restarts,
                    seed=args.seed,
                )
                if measured is None:
                    continue

                attack_angle, attack_distance, ne1_distance, nd2_distance = measured

                passed = (
                    abs(attack_distance - args.target_od1_c2) <= args.dist_tol
                    and abs(ne1_distance - args.target_trp_br1) <= args.dist_tol
                    and abs(nd2_distance - args.target_asn_br1) <= args.dist_tol
                    and abs(attack_angle - args.target_angle) <= args.angle_tol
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


if __name__ == "__main__":
    _cli_main()

