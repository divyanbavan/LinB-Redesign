## LinB Enzyme Design Pipeline

![LinB structure](LinB_Structure.png)

This repository provides a **reproducible, stage-based computational pipeline** for redesigning the haloalkane dehalogenase **LinB**, the enzyme that converts 1,2‑dibromoethane (EDB) into less harmful products. It is intended for **experimental scientists and computationally minded researchers** who want to go from an active-site motif to testable enzyme variants using modern structure-based design models.

The pipeline is organized into four major computational stages:

- **RFD3 (structure generation)**: generate backbone scaffolds around a LinB active-site motif and a transition-state–like model of the substrate.
- **LigandMPNN (sequence redesign)**: design amino‑acid sequences that are compatible with each RFD3 backbone and the bound ligand.
- **Boltz-2 (refolding / designability check)**: refold LigandMPNN designs and check whether the sequences reconstruct the intended backbone.
- **Filtering & analysis**: filter sequences by backbone RMSD and active‑site transition‑state geometry, and produce summary plots for experimental selection.

No sequence, structure, or training datasets are distributed here. **You provide your own inputs** (motifs, structures, LigandMPNN installation, Boltz models), and this repository gives you a clean, script‑driven workflow to organize and reproduce your runs.

---

### Repository structure

- **`src/`** – importable Python packages for each stage
  - `rfd3/` – RFD3‑related utilities (configuration stub and CLI wrapper)
  - `ligandmpnn/` – batch utilities for running LigandMPNN on RFD3 backbones
  - `boltz_refolding/` – batch utilities for running Boltz‑2 on YAML inputs
  - `analysis/` – RMSD and active‑site constraint analysis utilities
- **`scripts/`** – command‑line entry points (stage‑specific CLIs)
  - `generate_rfd3.py` – run RFD3 backbone generation
  - `run_ligandmpnn.py` – redesign sequences with LigandMPNN
  - `run_boltz_refolding.py` – refold sequences with Boltz‑2
  - `filter_and_plot.py` – filter and visualize final designs
- **`configs/`**
  - `rfd3_example.yaml` – example configuration stub for RFD3 / Foundry
- **Top‑level files**
  - `requirements.txt` – fully pinned Python dependencies for this pipeline
  - `pyproject.toml` – minimal packaging metadata (src layout)
  - `.gitignore` – ignores virtual environments, outputs, and large intermediates
  - `README.md` – this document

All stage scripts are **independent**: you can run any of them from a fresh shell as long as their expected inputs are present on disk.

---

### Installation and environment (venv‑based)

You are strongly encouraged to work in a **dedicated virtual environment**. The commands below assume a Unix‑like shell (macOS or Linux) and Python ≥ 3.11.

1. **Create and activate a virtual environment**

```bash
cd /path/to/LinB-Project
python -m venv .venv
source .venv/bin/activate
```

2. **Upgrade pip and install dependencies**

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

3. **Install RFD3 / Foundry model checkpoints**

The **RFD3** models are provided through the RosettaCommons **Foundry** package (`rc-foundry`). After installing `rc-foundry[all]` from `requirements.txt`, follow the official Foundry / RFD3 documentation, for example:

```bash
foundry install base-models --checkpoint-dir ~/.foundry/checkpoints
```

Consult the Foundry and RFD3 documentation for updated instructions and hardware requirements. This repository does **not** modify system packages, does **not** require `sudo`, and assumes all tools are installed inside your virtual environment or user account.

4. **(Optional) Install this project as a package**

```bash
python -m pip install -e .
```

This makes the `rfd3`, `ligandmpnn`, `boltz_refolding`, and `analysis` modules importable from anywhere inside the environment.

---

### Input expectations and directory layout

The pipeline assumes a **stage‑by‑stage directory layout**. You are free to change paths via CLI flags, but the defaults are:

- **RFD3 outputs**
  - Motif input: a PDB file containing the LinB active site and a TS‑like conformer of EDB (e.g. `LinB_TS_motif_with_DBE.pdb`).
  - RFD3 outputs: CIF/JSON files containing scaffolded backbones and metadata such as `diffused_index_map`, typically written under:
    - `LinB_outputs/` – JSON metadata (e.g. `LinB_TS_Input_LinB_unfixed_{i}_model_{j}.json`)
    - `PDB/` – PDB backbones converted from RFD3 outputs (e.g. `LinB_TS_Input_LinB_{i}_model_{j}.pdb`)

- **LigandMPNN outputs**
  - Input PDBs: backbones in `PDB/`.
  - Input JSON metadata: matching JSON files in `LinB_outputs/`.
  - Outputs:
    - `LigandMPNN_outputs/` – sequence designs and FASTA files
    - `LigandMPNN_outputs/seqs/` – per‑design FASTA files
    - `yamls/` – per‑design YAML files converted from FASTA (for Boltz)

- **Boltz‑2 outputs**
  - Input YAML: `yamls/LinB_TS_Input_LinB_unfixed_{i}_model_{j}.yaml`
  - Output PDBs:
    - `boltz_outputs/boltz_results_LinB_TS_Input_LinB_{i}_model_{j}/predictions/LinB_TS_Input_LinB_{i}_model_{j}/LinB_TS_Input_LinB_{i}_model_{j}_model_0.pdb`

- **Analysis inputs**
  - Reference PDBs: `PDB_corrected/` (experimentally corrected or manually curated backbones).
  - Boltz PDBs: under `boltz_outputs/` as above.
  - RFD3 JSON metadata: under `LinB_outputs/`.

You are responsible for preparing:

- The **motif PDB** for RFD3.
- A **LigandMPNN installation** (model weights and its `run.py` or equivalent).
- A **Boltz‑2 installation** (binary or CLI).
- Any **reference PDBs** for RMSD calculation.

No real data or model weights are bundled in this repository.

---

### Stage 1 – Generating RFD3 backbones

The RFD3 stage reproduces the behavior of the original notebook, including:

- Injecting a **custom `design_transforms.py`** into a cloned Foundry repository.
- Editing the downloaded **RFD3 checkpoint** to disable ligand conformer generation and set the desired ground‑truth conformer policy.
- Running the `rfd3 design` CLI with the edited checkpoint.

You should prepare:

- A cloned **Foundry** repository at `foundry/` (or point to it explicitly).
- A **checkpoint** downloaded with:

  ```bash
  foundry install rfd3 --checkpoint-dir ./checkpoints
  ```

  which will create `./checkpoints/rfd3_latest.ckpt`.
- An inputs JSON describing your motif and sampling settings (the notebook used `LinB_TS_Input.json`).

**Example command**

```bash
source .venv/bin/activate

# Clone Foundry next to this repo, if you haven't already:
# git clone https://github.com/RosettaCommons/foundry.git

python scripts/generate_rfd3.py \
  --foundry-root ./foundry \
  --local-design-transforms design_transforms.py \
  --checkpoint ./checkpoints/rfd3_latest.ckpt \
  --edited-checkpoint ./checkpoints/rfd3_latest_edited.ckpt \
  --inputs-json LinB_TS_Input.json \
  --out-dir LinB_outputs \
  --n-batches 1250 \
  --diffusion-batch-size 8
```

This will:

1. Copy `design_transforms.py` from the project root into
   `foundry/models/rfd3/src/rfd3/transforms/design_transforms.py`.
2. Load `./checkpoints/rfd3_latest.ckpt`, apply the same configuration edits used in the notebook, and save
   `./checkpoints/rfd3_latest_edited.ckpt`.
3. Run:

   ```bash
   rfd3 design \
     out_dir=<absolute path to LinB_outputs> \
     ckpt_path=./checkpoints/rfd3_latest_edited.ckpt \
     inputs=LinB_TS_Input.json \
     n_batches=1250 \
     diffusion_batch_size=8
   ```

so that your RFD3 runs are driven entirely by on‑disk configs and the edited checkpoint.

Each motif / seed / sample index `(i, j)` should ultimately yield:

- `LinB_outputs/LinB_TS_Input_LinB_unfixed_{i}_model_{j}.json`
- `PDB/LinB_TS_Input_LinB_{i}_model_{j}.pdb`

---

### Stage 2 – Sequence redesign with LigandMPNN

Once RFD3 backbones and metadata are available, you can run LigandMPNN in batch using the `run_ligandmpnn.py` CLI. This stage:

1. Iterates over integer indices `i` and `j`.
2. For each pair, loads the JSON metadata and extracts `diffused_index_map`.
3. Calls your LigandMPNN `run.py` (or similar) with:
   - `--pdb_path` pointing to the backbone PDB
   - `--out_folder` pointing to a design‑specific directory
   - `--fixed_residues` derived from `diffused_index_map`

**Example command**

```bash
source .venv/bin/activate
python scripts/run_ligandmpnn.py \
  --ligandmpnn-script /path/to/LigandMPNN/run.py \
  --base-dir . \
  --out-dir LigandMPNN_outputs \
  --start 0 --end 100 \
  --models 0 1 2 3
```

You can forward additional flags to LigandMPNN (e.g. number of sequences per backbone) using repeated `--extra-arg` options:

```bash
python scripts/run_ligandmpnn.py \
  --ligandmpnn-script /path/to/LigandMPNN/run.py \
  --base-dir . \
  --out-dir LigandMPNN_outputs \
  --extra-arg "--num_seq_per_sample 8" \
  --extra-arg "--temperature 0.1"
```

The exact set of LigandMPNN options may vary with the version you install; see the LigandMPNN documentation for details.

---

### Stage 3 – Refolding with Boltz‑2

The Boltz‑2 stage refolds LigandMPNN‑designed sequences to test whether they reconstruct the original backbone. It expects **YAML** inputs of the form:

```yaml
version: 1
sequences:
  - protein:
      id: A
      sequence: SEQUENCE_HERE
      msa: empty
```

You can generate these YAMLs from LigandMPNN FASTA outputs using the existing helper:

```bash
source .venv/bin/activate
python run_fasta_to_yaml.py \
  --fasta-dir LigandMPNN_outputs/seqs \
  --out-dir yamls
```

Then run Boltz‑2 across all YAMLs:

```bash
source .venv/bin/activate
python scripts/run_boltz_refolding.py \
  --yaml-dir yamls \
  --boltz-out-dir boltz_outputs \
  --start 0 --end 100 \
  --models 0 1 2 3 \
  --boltz-exe boltz \
  --boltz-subcmd predict \
  --boltz-args "--output_format pdb --use_msa_server"
```

You can adjust the index ranges and Boltz flags to match your compute budget and installation.

---

### Stage 4 – Filtering and plotting

The final stage combines backbone RMSD filtering and active‑site transition‑state checks into a single CLI:

1. **RMSD computation**: compare Boltz‑predicted PDBs to a set of corrected or reference PDBs in `PDB_corrected/`.
2. **TS filter**: re‑place a TS‑like DBE conformer into each passing structure and check distances/angles against thresholds.
3. **Plotting**: generate simple histograms of RMSD and geometric metrics (optional).

**Example command**

```bash
source .venv/bin/activate
python scripts/filter_and_plot.py \
  --corrected-pdb-dir PDB_corrected \
  --boltz-outputs-dir boltz_outputs \
  --linb-outputs-dir LinB_outputs \
  --rmsd-csv RMSD_values.csv \
  --constraints-csv DBE_constraint_results.csv \
  --rmsd-cutoff 2.0 \
  --make-plots \
  --plots-dir plots
```

This produces:

- `RMSD_values.csv` – backbone RMSD for each sample with available reference and Boltz prediction.
- `DBE_constraint_results.csv` – per‑sample transition‑state distances, angles, and pass/fail label.
- `plots/` – PNG plots summarizing RMSD and geometric distributions.

You can adjust the RMSD cutoff and, if needed, the geometric thresholds by editing `analysis/rmsd_filter.py` or wrapping its functions in your own analysis scripts.

---

### Running stages independently

Each stage can be run **independently in a fresh shell** once its input files exist:

- To re‑generate RFD3 backbones with a new motif or config, run only `scripts/generate_rfd3.py`.
- To re‑redesign sequences on existing backbones with different LigandMPNN settings, run only `scripts/run_ligandmpnn.py`.
- To re‑refold sequences with updated Boltz models, run only `scripts/run_boltz_refolding.py`.
- To re‑analyze an existing set of Boltz predictions (e.g. with stricter RMSD cutoffs), run only `scripts/filter_and_plot.py`.

There is **no hidden state across stages**: all communication happens via files and directories described above.

---

### Safety and reproducibility notes

- The pipeline is designed to be **safe on shared systems**:
  - No use of `sudo` or modification of system Python installations.
  - All dependencies are installed into a **project‑local `venv`**.
  - Outputs are written into user‑owned directories within the repository.
- **Reproducibility**:
  - `requirements.txt` pins Python dependencies to specific versions.
  - Stage scripts take explicit seeds where meaningful (e.g. LigandMPNN, RFD3 config).
  - All key configuration is surfaced via CLI flags or YAML files in `configs/`.

For long‑running jobs on clusters, you can invoke these scripts from your scheduler (e.g. SLURM) as standalone commands using the same arguments shown above.

