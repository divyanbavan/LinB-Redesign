"""
TS_modeler: utilities for placing a transition-state-like conformer of
1,2-dibromoethane (DBE) into the LinB active site.

This module is refactored from the original top-level TS_modeler.py so it
can live under src/analysis and be imported as `analysis.ts_modeler`.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import rdMolTransforms
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


@dataclass
class PDBAtom:
    record: str  # ATOM/HETATM
    serial: int
    name: str
    altloc: str
    resname: str
    chain: str
    resseq: int
    icode: str
    x: float
    y: float
    z: float
    occ: float
    b: float
    element: str
    line: str


def parse_pdb_atoms(pdb_lines: List[str]) -> List[PDBAtom]:
    atoms: List[PDBAtom] = []
    for line in pdb_lines:
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        record = line[0:6].strip()
        serial = int(line[6:11])
        name = line[12:16].strip()
        altloc = line[16:17].strip()
        resname = line[17:20].strip()
        chain = line[21:22].strip()
        resseq = int(line[22:26])
        icode = line[26:27].strip()
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        occ = float(line[54:60]) if line[54:60].strip() else 1.0
        b = float(line[60:66]) if line[60:66].strip() else 0.0
        element = line[76:78].strip() if len(line) >= 78 else ""
        if not element:
            element = "".join([c for c in name if c.isalpha()])[:2].title()
        atoms.append(
            PDBAtom(
                record,
                serial,
                name,
                altloc,
                resname,
                chain,
                resseq,
                icode,
                x,
                y,
                z,
                occ,
                b,
                element,
                line.rstrip("\n"),
            )
        )
    return atoms


def select_atom_coord(
    atoms: List[PDBAtom],
    resseq: int,
    atom_name: str,
    resname: Optional[str] = None,
    chain: Optional[str] = None,
) -> np.ndarray:
    candidates = []
    for a in atoms:
        if a.resseq != resseq:
            continue
        if chain is not None and a.chain != chain:
            continue
        if resname is not None and a.resname.upper() != resname.upper():
            continue
        if a.name.strip().upper() != atom_name.strip().upper():
            continue
        alt = a.altloc.strip().upper()
        alt_rank = 0 if alt in ("", "A") else 1
        candidates.append((alt_rank, a))
    if not candidates:
        msg = f"Could not find atom {atom_name} in residue {resseq}" + (
            f" (resname {resname})" if resname else ""
        ) + (f" chain {chain}" if chain else "")
        raise ValueError(msg)
    candidates.sort(key=lambda t: t[0])
    a = candidates[0][1]
    return np.array([a.x, a.y, a.z], dtype=float)


def generate_dbe_ts_conformer(
    dihedral_deg: float = -91.98,
    seed: int = 1,
    n_embed_tries: int = 20,
) -> Tuple[Chem.Mol, Dict[str, int]]:
    """
    Returns RDKit Mol with Hs and a single conformer.

    Atom mapping (indices):
    Br1 = 0, C2 = 1, C3 = 2, Br4 = 3 for BrCCBr after AddHs.
    """
    mol = Chem.AddHs(Chem.MolFromSmiles("BrCCBr"))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 0

    for _ in range(n_embed_tries):
        if AllChem.EmbedMolecule(mol, params) == 0:
            break
    else:
        raise RuntimeError("RDKit failed to embed DBE in 3D after multiple attempts.")

    conf = mol.GetConformer()
    rdMolTransforms.SetDihedralDeg(conf, 0, 1, 2, 3, float(dihedral_deg))

    ff = AllChem.UFFGetMoleculeForceField(mol, confId=0)
    ff.UFFAddTorsionConstraint(
        0, 1, 2, 3, False, float(dihedral_deg - 1.0), float(dihedral_deg + 1.0), 200.0
    )
    ff.Initialize()
    ff.Minimize(maxIts=500)

    atom_map = {"BR1": 0, "C2": 1, "C3": 2, "BR4": 3}
    return mol, atom_map


def mol_coords(mol: Chem.Mol) -> np.ndarray:
    conf = mol.GetConformer()
    coords = np.zeros((mol.GetNumAtoms(), 3), dtype=float)
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        coords[i] = [p.x, p.y, p.z]
    return coords


def angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle ABC in degrees."""
    v1 = a - b
    v2 = c - b
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-8 or n2 < 1e-8:
        return float("nan")
    cosang = np.dot(v1, v2) / (n1 * n2)
    cosang = max(-1.0, min(1.0, cosang))
    return math.degrees(math.acos(cosang))


def rotation_align_vectors(v_from: np.ndarray, v_to: np.ndarray) -> Rotation:
    """Return Rotation that maps v_from to v_to."""
    v_from = v_from / np.linalg.norm(v_from)
    v_to = v_to / np.linalg.norm(v_to)
    cross = np.cross(v_from, v_to)
    dot = float(np.dot(v_from, v_to))
    if np.linalg.norm(cross) < 1e-10:
        if dot > 0.999999:
            return Rotation.identity()
        axis = np.array([1.0, 0.0, 0.0])
        if abs(v_from[0]) > 0.9:
            axis = np.array([0.0, 1.0, 0.0])
        axis = axis - v_from * np.dot(axis, v_from)
        axis = axis / np.linalg.norm(axis)
        return Rotation.from_rotvec(axis * math.pi)
    axis = cross / np.linalg.norm(cross)
    ang = math.acos(max(-1.0, min(1.0, dot)))
    return Rotation.from_rotvec(axis * ang)


def build_kdtree_for_clashes(atoms: List[PDBAtom], exclude_h: bool = True) -> cKDTree:
    coords = []
    for a in atoms:
        if exclude_h and a.element.upper() in ("H", "D"):
            continue
        coords.append([a.x, a.y, a.z])
    if not coords:
        raise ValueError("No atoms available to build KDTree.")
    return cKDTree(np.array(coords, dtype=float))


def format_pdb_hetatm(
    serial: int,
    name: str,
    resname: str,
    chain: str,
    resseq: int,
    x: float,
    y: float,
    z: float,
    element: str,
    occ: float = 1.00,
    b: float = 0.00,
) -> str:
    name_field = f"{name:>4s}"[:4]
    element_field = f"{element:>2s}"[:2]
    return (
        f"HETATM{serial:5d} {name_field} {resname:>3s} {chain:1s}"
        f"{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}"
        f"{occ:6.2f}{b:6.2f}          {element_field}"
    )


def write_output_pdb(
    pdb_lines: List[str],
    ligand_lines: List[str],
    out_path: str,
    remove_chain: Optional[str] = None,
) -> None:
    out: List[str] = []
    for line in pdb_lines:
        if remove_chain and (line.startswith("ATOM") or line.startswith("HETATM")):
            if len(line) > 21 and line[21:22].strip() == remove_chain:
                continue
        if line.startswith("END"):
            continue
        out.append(line.rstrip("\n"))
    out.extend(ligand_lines)
    out.append("END")
    with open(out_path, "w") as f:
        f.write("\n".join(out) + "\n")


def _cli_main() -> None:
    """
    Preserve the original CLI entry point semantics for direct script usage.
    """
    p = argparse.ArgumentParser(
        description=(
            "Place a TS-like DBE conformer into LinB active site and write PDB "
            "with DBE as chain L."
        )
    )
    p.add_argument("--linb_pdb", required=True, help="Input LinB PDB path.")
    p.add_argument("--out_pdb", required=True, help="Output PDB path.")
    p.add_argument(
        "--remove_chain",
        default="L",
        help=(
            "Remove existing atoms from this chain before writing DBE "
            "(default: L). Use '' to disable."
        ),
    )
    p.add_argument(
        "--asp_res",
        type=int,
        default=108,
        help="Asp nucleophile residue number (default: 108).",
    )
    p.add_argument(
        "--asp_atom",
        default="OD1",
        help="Asp nucleophile atom name (default: OD1).",
    )
    p.add_argument(
        "--asn_res",
        type=int,
        default=38,
        help="Asn halide-stabilizing residue number (default: 38).",
    )
    p.add_argument(
        "--asn_atom",
        default="ND2",
        help="Asn halide-stabilizing atom name (default: ND2).",
    )
    p.add_argument(
        "--trp_res",
        type=int,
        default=109,
        help="Trp halide-stabilizing residue number (default: 109).",
    )
    p.add_argument(
        "--trp_atom",
        default="NE1",
        help="Trp halide-stabilizing atom name (default: NE1).",
    )
    p.add_argument(
        "--chain",
        default=None,
        help="Optional: restrict anchor search to this protein chain (e.g. 'A').",
    )

    # TS defaults from paper
    p.add_argument(
        "--target_od1_c2",
        type=float,
        default=1.80,
        help="Target distance Asp(OD1)-C2 in Å (default 1.80).",
    )
    p.add_argument(
        "--target_angle",
        type=float,
        default=176.5,
        help="Target angle Asp(OD1)-C2-Br1 in degrees (default 176.5).",
    )
    p.add_argument(
        "--target_asn_br1",
        type=float,
        default=3.60,
        help="Target distance Asn(ND2)-Br1 in Å (default 3.60).",
    )
    p.add_argument(
        "--target_trp_br1",
        type=float,
        default=3.70,
        help="Target distance Trp(NE1)-Br1 in Å (default 3.70).",
    )
    p.add_argument(
        "--dbe_dihedral",
        type=float,
        default=-91.98,
        help="Target DBE dihedral Br1-C2-C3-Br4 in degrees (default -91.98).",
    )

    p.add_argument(
        "--clash_cutoff",
        type=float,
        default=2.0,
        help="Distance cutoff for clash penalty in Å (default 2.0).",
    )
    p.add_argument(
        "--clash_weight",
        type=float,
        default=0.1,
        help="Weight of clash penalty term (default 0.1).",
    )
    p.add_argument(
        "--n_restarts",
        type=int,
        default=12,
        help="Number of random restarts (default 12).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Random seed for RDKit + optimization restarts.",
    )
    args = p.parse_args()

    with open(args.linb_pdb, "r") as f:
        pdb_lines = f.readlines()
    atoms = parse_pdb_atoms(pdb_lines)

    chain = args.chain
    asp = select_atom_coord(atoms, args.asp_res, args.asp_atom, resname="ASP", chain=chain)
    asn = select_atom_coord(atoms, args.asn_res, args.asn_atom, resname="ASN", chain=chain)
    trp = select_atom_coord(atoms, args.trp_res, args.trp_atom, resname="TRP", chain=chain)

    mol, amap = generate_dbe_ts_conformer(dihedral_deg=args.dbe_dihedral, seed=args.seed)
    coords0 = mol_coords(mol)

    idx_br1 = amap["BR1"]
    idx_c2 = amap["C2"]

    v = (asn + trp) / 2.0 - asp
    if np.linalg.norm(v) < 1e-6:
        v = np.array([1.0, 0.0, 0.0])
    v = v / np.linalg.norm(v)

    c2_target = asp + v * float(args.target_od1_c2)
    br1_target = c2_target + v * float(
        np.linalg.norm(coords0[idx_br1] - coords0[idx_c2])
    )

    v0 = coords0[idx_br1] - coords0[idx_c2]
    R0 = rotation_align_vectors(v0, v)
    coords_rot = R0.apply(coords0)
    t0 = c2_target - coords_rot[idx_c2]

    kdt = build_kdtree_for_clashes(atoms, exclude_h=True)

    rng = np.random.default_rng(args.seed)

    sig_d = 0.15  # Å
    sig_ang = 2.0  # degrees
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
        ang = angle_deg(asp, c2, br1)

        e = 0.0
        e += w_od1 * (d_od1 - args.target_od1_c2) ** 2
        e += w_asn * (d_asn - args.target_asn_br1) ** 2
        e += w_trp * (d_trp - args.target_trp_br1) ** 2
        e += w_ang * (ang - args.target_angle) ** 2

        if args.clash_weight > 0:
            for i in range(coords.shape[0]):
                if mol.GetAtomWithIdx(i).GetSymbol().upper() == "H":
                    continue
                neighbors = kdt.query_ball_point(coords[i], r=args.clash_cutoff)
                if not neighbors:
                    continue
                dists, _ = kdt.query(
                    coords[i],
                    k=min(8, len(neighbors)),
                    distance_upper_bound=args.clash_cutoff,
                )
                dists = np.atleast_1d(dists)
                for d in dists:
                    if not np.isfinite(d):
                        continue
                    if d < args.clash_cutoff:
                        e += args.clash_weight * (args.clash_cutoff - d) ** 2
        return float(e)

    best = None
    best_val = float("inf")

    starts = [np.zeros(6, dtype=float)]
    for _ in range(max(0, args.n_restarts - 1)):
        rv = rng.normal(0.0, 0.5, size=3)  # radians
        dt = rng.normal(0.0, 1.0, size=3)  # Å
        starts.append(np.concatenate([rv, dt]).astype(float))

    for x0 in starts:
        res = minimize(
            objective,
            x0,
            method="Powell",
            options={"maxiter": 2000, "ftol": 1e-6, "xtol": 1e-6},
        )
        if res.fun < best_val:
            best_val = float(res.fun)
            best = res.x

    if best is None:
        raise RuntimeError("Optimization failed unexpectedly.")

    R = Rotation.from_rotvec(best[0:3]) * R0
    coords_final = R.apply(coords0) + (t0 + best[3:6])

    br1 = coords_final[idx_br1]
    c2 = coords_final[idx_c2]
    d_od1 = np.linalg.norm(c2 - asp)
    d_asn = np.linalg.norm(br1 - asn)
    d_trp = np.linalg.norm(br1 - trp)
    ang = angle_deg(asp, c2, br1)

    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, coords_final[i].tolist())
    dihed = rdMolTransforms.GetDihedralDeg(conf, 0, 1, 2, 3)

    sys.stderr.write("Placed DBE with the following achieved constraints:\n")
    sys.stderr.write(
        f"  Asp{args.asp_res}({args.asp_atom})–C2 distance: {d_od1:6.3f} Å "
        f"(target {args.target_od1_c2:.2f})\n"
    )
    sys.stderr.write(
        f"  Asn{args.asn_res}({args.asn_atom})–Br1 distance: {d_asn:6.3f} Å "
        f"(target {args.target_asn_br1:.2f})\n"
    )
    sys.stderr.write(
        f"  Trp{args.trp_res}({args.trp_atom})–Br1 distance: {d_trp:6.3f} Å "
        f"(target {args.target_trp_br1:.2f})\n"
    )
    sys.stderr.write(
        f"  Angle Asp–C2–Br1:                 {ang:6.2f} ° "
        f"(target {args.target_angle:.1f})\n"
    )
    sys.stderr.write(
        f"  DBE dihedral Br1–C2–C3–Br4:       {dihed:6.2f} ° "
        f"(target {args.dbe_dihedral:.2f})\n"
    )

    name_by_idx = {
        0: "BR1",
        1: "C2",
        2: "C3",
        3: "BR4",
        4: "H21",
        5: "H22",
        6: "H31",
        7: "H32",
    }

    max_serial = 0
    for a in atoms:
        max_serial = max(max_serial, a.serial)
    serial = max_serial + 1

    ligand_lines: List[str] = []
    order = [0, 1, 2, 3, 4, 5, 6, 7]
    for i in order:
        atom = mol.GetAtomWithIdx(i)
        pos = coords_final[i]
        element = atom.GetSymbol().upper()
        if element == "BR":
            element = "Br"
        line = format_pdb_hetatm(
            serial=serial,
            name=name_by_idx.get(i, atom.GetSymbol()),
            resname="DBE",
            chain="L",
            resseq=1,
            x=float(pos[0]),
            y=float(pos[1]),
            z=float(pos[2]),
            element=element,
            occ=1.00,
            b=0.00,
        )
        ligand_lines.append(line)
        serial += 1
    ligand_lines.append("TER")

    remove_chain = args.remove_chain if args.remove_chain else None
    write_output_pdb(pdb_lines, ligand_lines, args.out_pdb, remove_chain=remove_chain)


if __name__ == "__main__":
    _cli_main()

