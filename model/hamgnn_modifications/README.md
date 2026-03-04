# HamGNN Modifications for UniHam

This directory contains the modified HamGNN source files used to train and run inference on the UniHam dataset. Below is a detailed explanation of each modification compared to the [original HamGNN](https://github.com/QuantumLab-ZY/HamGNN) codebase.

## Overview of Changes

| File | Original Lines | Modified Lines | Key Changes |
|------|---------------|----------------|-------------|
| `main.py` | 503 | 552 | DDP training support, custom NCCL timeout, warmup scheduler |
| `graph_data.py` | 522 | 747 | MultiLMDB dataset, sequential file access, split file support |
| `Model.py` | 511 | 870 | DDP-safe inference, per-rank NPY saving, rank-aware logging |
| `base_model.py` | 290 | 361 | Graph validation (cell volume, edge explosion checks) |
| `config_parsing.py` | 217 | 224 | Warmup parameters, gradient accumulation, checkpoint saving interval |

## File-by-File Modification Details

### 1. `main.py` — Training Entry Point

**Original location**: `HamGNN_v_2_1/main.py`

Key modifications:

- **Custom DDP Plugin** (`CustomDDPPlugin`): Extends `DDPPlugin` to set a custom NCCL timeout (default 90 minutes instead of 10 minutes). This is critical for large-scale training where gradient synchronization can be slow.

- **Multi-LMDB Sequential Access**: Added environment variable `SEQUENTIAL_FILE_ACCESS` to enable sequential reading across multiple LMDB files. This optimizes for mixed storage environments (local SSD + network storage) by reading local data first, avoiding DDP synchronization waits.

- **Warmup Learning Rate Scheduler**: Added support for warmup steps/epochs before the standard ReduceLROnPlateau scheduler. Configurable via `warmup_steps` or `warmup_epochs` in `optim_params`.

- **Gradient Accumulation**: Support for accumulating gradients across multiple steps before applying an update, enabling effective larger batch sizes.

### 2. `graph_data.py` — Data Loading

**Original location**: `HamGNN_v_2_1/data/graph_data.py`

Key modifications:

- **`MultiLMDBGraphDataset` class**: A new Dataset class that can load data from multiple LMDB files. Features:
  - Concatenates multiple LMDB files into a single logical dataset
  - Supports sequential file access mode (read from local storage first)
  - Index mapping across files with cumulative offsets
  - Per-file lazy LMDB environment initialization

- **Split File Support**: Added `split_file` parameter to `LMDBDataModule` to load pre-defined train/val/test splits from a JSON file, instead of random splitting. This ensures reproducible experiments.

- **Robust Data Loading**: Enhanced error handling for corrupted LMDB entries and out-of-bounds indices.

### 3. `Model.py` — Model Architecture & Inference

**Original location**: `HamGNN_v_2_1/models/Model.py`

Key modifications:

- **DDP-Safe Inference**: Modified `on_test_epoch_end()` to:
  - Accumulate test outputs per-rank during distributed inference
  - Synchronize log directory paths across ranks using broadcast
  - Save predictions as `prediction_hamiltonian_rank{N}.npy` (one file per GPU rank)
  - Avoid deadlocks by ensuring all ranks participate in collective operations

- **Per-Rank NPY Output**: During distributed testing, each rank saves its own prediction file. These can be merged post-hoc to produce the complete prediction.

- **Rank-Aware Logging**: Debug logging includes the DDP rank ID to aid in diagnosing distributed training issues.

### 4. `base_model.py` — Graph Generation

**Original location**: `HamGNN_v_2_1/models/base_model.py`

Key modifications:

- **Cell Volume Validation**: Added a check for collapsed unit cells (volume < 0.1 Å³) during graph generation. Prints a warning when detected, helping identify problematic structures in large datasets.

- **Edge Explosion Detection**: Added a check for abnormally large numbers of edges (>500 per atom or >1M total). Raises an error to prevent GPU out-of-memory crashes, which is critical for unsupervised large-scale training on diverse materials.

### 5. `config_parsing.py` — Configuration

**Original location**: `HamGNN_v_2_1/config/config_parsing.py`

Key modifications:

- **Warmup Parameters**: Added default configuration entries:
  - `warmup_steps` (default: 0) — Number of warmup steps
  - `warmup_epochs` (default: 0) — Number of warmup epochs

- **Gradient Accumulation**: Added `accumulation_steps` (default: 1) to config defaults.

- **Checkpoint Saving**: Added `save_every_n_steps` (default: 0) for periodic checkpoint saving during long training runs.

## How to Apply Modifications

To apply these modifications to the original HamGNN:

1. Clone the original HamGNN repository
2. Replace the following files with the versions from this directory:
   - `HamGNN_v_2_1/main.py` ← `main.py`
   - `HamGNN_v_2_1/data/graph_data.py` ← `graph_data.py`
   - `HamGNN_v_2_1/models/Model.py` ← `Model.py`
   - `HamGNN_v_2_1/models/base_model.py` ← `base_model.py`
   - `HamGNN_v_2_1/config/config_parsing.py` ← `config_parsing.py`
3. Install the modified package: `pip install -e .`

Alternatively, use the complete modified version in `model/HamGNN/` which has all changes pre-applied.

## Training Configuration for UniHam

Key configuration settings used for training on the UniHam dataset:

```yaml
output_nets:
  HamGNN_out:
    nao_max: 26          # Full periodic table coverage
    soc_switch: True     # SOC enabled
    ham_type: openmx
    add_H0: True

representation_nets:
  HamGNN_pre:
    cutoff: 26.0
    num_layers: 3
    num_types: 96

optim_params:
  lr: 0.01
  warmup_epochs: 5      # New: warmup for stable training start
  accumulation_steps: 4  # New: effective batch size = 4

setup:
  num_gpus: 8           # Multi-GPU DDP training
  precision: 32
```
