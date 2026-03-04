# DeepH Setup Guide

DeepH is an E(3)-equivariant deep learning framework for predicting density functional theory (DFT) Hamiltonians. Due to licensing restrictions, DeepH is not included in this repository. This guide explains how to obtain and set up DeepH for use with the UniHam benchmark.

## Obtaining DeepH

DeepH (specifically the `deepx` package with `dock` computation tools) needs to be obtained separately. Please contact the DeepH development team for access.

## Installation

### Install from Wheel

```bash
pip install deepx-1.0.6+light-py3-none-any.whl
```

### Verify Installation

```bash
# Check that the dock CLI tool is available
dock --help

# Verify specific subcommands
dock compute eigen --help
```

## DeepH Inference

### Step 1: Prepare Data

DeepH requires preprocessed data in its specific H5 format. The data should include:
- `POSCAR`: Crystal structure file
- `overlap.h5`: Overlap matrix
- `info.json`: Structure metadata (lattice, atomic species, etc.)
- `hamiltonian.h5`: Ground truth Hamiltonian (for evaluation only)

### Step 2: Configure Inference

Create a TOML configuration file for DeepH inference. Key settings:

```toml
[basic]
model_dir = "/path/to/checkpoint/deeph/model"
data_dir = "/path/to/processed_data"
output_dir = "/path/to/predictions"

[predict]
device = "cpu"  # or "cuda"
```

### Step 3: Run Inference

```bash
dock predict --config predict.toml
```

## Using DeepH `dock` Tools for Benchmark

The benchmark evaluation pipeline (steps 2-4 in `benchmark/band_dos_eval/`) requires the `dock` command-line tool for:

- **`dock compute eigen find-fermi`**: Calculate Fermi energy levels
- **`dock compute eigen calc-dos`**: Calculate density of states
- **`dock compute eigen calc-band`**: Calculate band structures
- **`dock compute eigen plot-band`**: Plot band structures

These tools operate on the DeepH data format (POSCAR + overlap.h5 + hamiltonian.h5 + info.json).

## DeepH Checkpoint

The pretrained DeepH model checkpoint is provided in `checkpoint/deeph/model/`, which includes:
- `train.toml`: Training configuration
- `variables.json`: Model variables
- `params/`: Model parameters (best and latest)
- `states/`: Training states
