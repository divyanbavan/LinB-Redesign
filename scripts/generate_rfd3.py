#!/usr/bin/env python3
"""
generate_rfd3.py

Entry-point for running the RFD3 backbone generation stage with the same
behavior as the original notebook:

- Replace the default `design_transforms.py` inside a cloned Foundry repo
  with the project-specific version in this repository.
- Edit the downloaded RFD3 checkpoint in-place to disable ligand conformer
  generation and set the desired ground-truth conformer policy.
- Call the `rfd3 design` CLI with the edited checkpoint.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Sequence

import torch


def replace_design_transforms(foundry_root: Path, local_design_transforms: Path) -> None:
    """
    Copy the local design_transforms.py into the cloned Foundry repo, mirroring
    the behavior in the original notebook:

        source_file = "design_transforms.py"
        target_dir = "foundry/models/rfd3/src/rfd3/transforms"
    """
    target_dir = foundry_root / "models" / "rfd3" / "src" / "rfd3" / "transforms"
    target_file = target_dir / local_design_transforms.name

    if not target_dir.is_dir():
        raise FileNotFoundError(
            f"Expected Foundry RFD3 transforms directory not found: {target_dir}"
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    if target_file.exists():
        target_file.unlink()

    shutil.copy2(local_design_transforms, target_dir)
    print(f"Replaced design_transforms.py at {target_file}")


def edit_checkpoint(
    ckpt_path: Path,
    edited_ckpt_path: Path,
) -> None:
    """
    Load an RFD3 checkpoint, apply the same config edits used in the notebook,
    and save to a new file.
    """
    print(f"Loading checkpoint from {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    transform_cfg = checkpoint["train_cfg"]["datasets"]["val"]["unconditional"]["dataset"]["transform"]
    transform_cfg["ground_truth_conformer_policy"] = "REPLACE"
    transform_cfg["generate_conformers"] = False
    transform_cfg["provide_reference_conformer_when_unmasked"] = False

    edited_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, edited_ckpt_path)
    print(f"Saved edited checkpoint to {edited_ckpt_path}")


def run_rfd3_design(
    out_dir: Path,
    ckpt_path: Path,
    inputs_json: Path,
    n_batches: int,
    diffusion_batch_size: int,
    rfd3_exe: str = "rfd3",
    extra_args: Sequence[str] | None = None,
) -> None:
    """
    Call the `rfd3 design` CLI, matching the notebook command:

        rfd3 design \\
          out_dir=inference_outputs/LinB_outputs \\
          ckpt_path=./checkpoints/rfd3_latest_edited.ckpt \\
          inputs=./LinB_TS_Input.json \\
          n_batches=1250 \\
          diffusion_batch_size=8
    """
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    hydra_args = [
        f"out_dir={out_dir}",
        f"ckpt_path={ckpt_path}",
        f"inputs={inputs_json}",
        f"n_batches={n_batches}",
        f"diffusion_batch_size={diffusion_batch_size}",
    ]
    if extra_args:
        hydra_args.extend(extra_args)

    cmd = [rfd3_exe, "design"] + hydra_args
    print("Running RFD3 design:", " ".join(shlex.quote(c) for c in cmd))
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Generate backbone designs with RFD3 using a custom design_transforms.py "
            "and an edited RFD3 checkpoint, mirroring the original notebook workflow."
        )
    )

    # Paths related to RFD3 / Foundry
    ap.add_argument(
        "--foundry-root",
        type=Path,
        default=Path("foundry"),
        help="Path to a cloned Foundry repository (default: ./foundry). "
        "If it exists, design_transforms.py will be copied into "
        "models/rfd3/src/rfd3/transforms inside this tree.",
    )
    ap.add_argument(
        "--local-design-transforms",
        type=Path,
        default=Path("design_transforms.py"),
        help="Path to the project-specific design_transforms.py to inject into Foundry.",
    )

    # Checkpoint editing
    ap.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the original RFD3 checkpoint (e.g. ./checkpoints/rfd3_latest.ckpt).",
    )
    ap.add_argument(
        "--edited-checkpoint",
        type=Path,
        default=Path("./checkpoints/rfd3_latest_edited.ckpt"),
        help="Path to write the edited RFD3 checkpoint "
        "(default: ./checkpoints/rfd3_latest_edited.ckpt).",
    )

    # Inference settings
    ap.add_argument(
        "--inputs-json",
        type=Path,
        default=Path("LinB_TS_Input.json"),
        help="JSON file describing RFD3 inputs, as in the original notebook.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("LinB_outputs"),
        help="Directory where RFD3 outputs will be written (default: LinB_outputs).",
    )
    ap.add_argument(
        "--n-batches",
        type=int,
        default=1250,
        help="Number of diffusion batches to run (default: 1250).",
    )
    ap.add_argument(
        "--diffusion-batch-size",
        type=int,
        default=8,
        help="Number of designs per diffusion batch (default: 8).",
    )
    ap.add_argument(
        "--rfd3-exe",
        default="rfd3",
        help="Name or path of the RFD3 CLI executable (default: 'rfd3').",
    )
    ap.add_argument(
        "--extra-arg",
        dest="extra_args",
        action="append",
        default=None,
        help="Additional Hydra overrides to pass through to `rfd3 design` "
        "(can be given multiple times).",
    )
    ap.add_argument(
        "--skip-design-transforms-replacement",
        action="store_true",
        help="If set, do not attempt to copy design_transforms.py into the Foundry repo.",
    )
    ap.add_argument(
        "--skip-checkpoint-edit",
        action="store_true",
        help="If set, do not edit the checkpoint; use --checkpoint as-is.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    # 1) Replace design_transforms.py inside Foundry, if requested
    if not args.skip_design_transforms_replacement:
        if not args.foundry_root.is_dir():
            raise FileNotFoundError(
                f"--foundry-root {args.foundry_root} does not exist. "
                "Clone the Foundry repo there or pass --skip-design-transforms-replacement."
            )
        if not args.local_design_transforms.is_file():
            raise FileNotFoundError(
                f"Local design_transforms.py not found at {args.local_design_transforms}"
            )
        replace_design_transforms(args.foundry_root, args.local_design_transforms)

    # 2) Edit checkpoint, if requested
    ckpt_for_inference = args.checkpoint
    if not args.skip_checkpoint_edit:
        ckpt_for_inference = args.edited_checkpoint
        edit_checkpoint(args.checkpoint, args.edited_checkpoint)

    # 3) Run RFD3 design with the edited checkpoint
    extra_args: Sequence[str] | None = args.extra_args
    run_rfd3_design(
        out_dir=args.out_dir,
        ckpt_path=ckpt_for_inference,
        inputs_json=args.inputs_json,
        n_batches=args.n_batches,
        diffusion_batch_size=args.diffusion_batch_size,
        rfd3_exe=args.rfd3_exe,
        extra_args=extra_args or [],
    )


if __name__ == "__main__":
    main()

