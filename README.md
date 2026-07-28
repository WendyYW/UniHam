# UniHam: A Large-Scale SOC-Complete Dataset and Benchmark for Hamiltonian Learning in Materials

This repository provides the dataset, pretrained models, and benchmark evaluation code for the paper:

> **UniHam: A Large-Scale SOC-Complete Dataset and Benchmark for Hamiltonian Learning in Materials**

## Overview

UniHam is a large-scale Hamiltonian learning dataset covering **80,000+** diverse crystalline materials with full **spin-orbit coupling (SOC)** treatment. The dataset is generated from first-principles DFT calculations using OpenMX with consistent high-quality settings across all materials. The benchmark evaluates Hamiltonian prediction accuracy through:

- **Hamiltonian MAE**: Direct comparison of predicted vs. ground-truth Hamiltonian matrices
- **Band Structure**: Energy band comparison metrics (MAE, R², band gap error)
- **Density of States (DOS)**: DOS comparison near the Fermi level

Two models are benchmarked: **HamGNN** and **DeepH**.

## Repository Structure

```
Uni-Ham/
├── README.md                          # This file
├── LICENSE
├── requirements.txt                   # Global Python dependencies
│
├── data/
│   └── test_60a/                      # Test dataset (100 example structures)
│       └── <structure_name>/          # Each structure contains:
│           ├── openmx.dat             # OpenMX input file
│           ├── openmx.out             # OpenMX output file
│           ├── openmx.scfout          # SCF output (binary)
│           └── openmx.std             # Standard output log
│
├── model/
│   ├── HamGNN/                        # Modified HamGNN (for inference)
│   ├── HamGNN-original/              # Original HamGNN source code
│   ├── hamgnn_modifications/         # Diff files + modification guide
│   └── DeepH/                        # DeepH setup instructions
│
├── checkpoint/
│   ├── hamgnn/
│   │   └── checkpoint.ckpt           # HamGNN pretrained weights 
│   └── deeph/
│       └── model/                    # DeepH pretrained model
│
└── benchmark/                         # Benchmark evaluation pipeline
    ├── hamiltonian_mae/              # Hamiltonian MAE evaluation
    ├── format_convert/               # NPY → H5 format conversion
    └── band_dos_eval/                # Band structure & DOS evaluation
```

## Dataset

The full UniHam dataset contains **80,000+** structures for training and **2,001** structures for testing. Due to size constraints, this repository includes **10 example structures** from the test set.

**Full dataset download**: The complete dataset can be downloaded selectively using our provided tools. 

- **Index File**: `wget https://ai4m.nscc-gz.cn/datasets/public/uni-ham/index.txt`
- **Download Scripts**: We provide `download_data.sh` (Bash) and `download_data.py` (Python) to help you fetch a specific number of items or specific file types (e.g., only `.out` files).

**Example usage:**
```bash
# Download the first 50 items (all file types)
./download_data.sh 50

# Download only .out files for the first 100 items
python download_data.py -n 100 -e out

Each structure directory contains:
| File | Description |
|------|-------------|
| `openmx.dat` | OpenMX input configuration |
| `openmx.out` | OpenMX calculation output with orbital/structure info |
| `openmx.scfout` | Binary SCF output containing Hamiltonian matrices |
| `openmx.std` | Standard output log |
```
## Checkpoint

The checkpoints for HamGNN and DeepH can be downloaded from the links below. To run the tests directly, please place them into their respective directories: `checkpoint/hamgnn/` and `checkpoint/deeph/`.

- **HamGNN**: [Download Link](https://drive.google.com/file/d/1r-strlX457q_Z0uIbxA8r_Dyt1IpZUoE/view?usp=drive_link)
- **DeepH**: [Download Link](https://drive.google.com/file/d/1nrmTsQchG1vyk9i4-sBCYxcKfIww62_D/view?usp=drive_link)

## Quick Start

### 1. Environment Setup

```bash
# Create conda environment for HamGNN
conda env create -f model/HamGNN/HamGNN.yaml
conda activate hamgnn

# Install HamGNN
cd model/HamGNN
pip install -e .
```

### 2. HamGNN Inference

```bash
# Prepare a config YAML for inference (see model/HamGNN/config_examples/)
# Set stage: test, checkpoint_path, and graph_data_path in config

cd model/HamGNN
python -m HamGNN_v_2_1.main --config <your_config.yaml>
```

See [model/HamGNN/README.md](model/HamGNN/README.md) for detailed inference instructions.

### 3. DeepH Inference

DeepH requires a separate installation. See [model/DeepH/README.md](model/DeepH/README.md) for setup instructions.

### 4. Benchmark Evaluation

The benchmark pipeline consists of three stages:

#### Stage 1: Hamiltonian MAE

```bash
# Compare predicted H5 files against ground truth
python benchmark/hamiltonian_mae/batch_compare_h5_mae.py \
    --pred-dir /path/to/predictions \
    --ref-dir /path/to/ground_truth \
    --output results.csv

# Compute average MAE from CSV
python benchmark/hamiltonian_mae/cal_h5_mae_avg.py --csv results.csv
```

#### Stage 2: Format Conversion (HamGNN → DeepH H5)

```bash
# Convert HamGNN NPY predictions to DeepH H5 format
python benchmark/format_convert/batch_convert_npy_to_h5.py \
    --pred-dir /path/to/npy_predictions \
    --deeph-ref-dir /path/to/deeph_reference \
    --graph-data-dir /path/to/graph_data \
    --output-dir /path/to/output_h5 \
    --converter-script benchmark/format_convert/npy_to_deeph_h5.py
```

#### Stage 3: Band Structure & DOS Evaluation

```bash
# Step 0: Extract occupation numbers from OpenMX output
python benchmark/band_dos_eval/step0_get_occupation.py --data-dir /path/to/data

# Step 1: Prepare evaluation workspace
python benchmark/band_dos_eval/step1_prepare_data.py \
    --occupation-file occupation_list.txt \
    --gt-dir /path/to/gt_deeph \
    --pred-dir /path/to/pred_h5 \
    --work-dir /path/to/workspace

# Step 2: Calculate Fermi energy (requires DeepH dock tool)
python benchmark/band_dos_eval/step2_calc_fermi.py --work-dir /path/to/workspace

# Step 3: Calculate DOS
python benchmark/band_dos_eval/step3_calc_dos.py --work-dir /path/to/workspace

# Step 4: Calculate band structure
python benchmark/band_dos_eval/step4_calc_band.py --work-dir /path/to/workspace

# Compute band metrics
python benchmark/band_dos_eval/calc_band_metrics.py --work-dir /path/to/workspace

# Compute DOS metrics
python benchmark/band_dos_eval/calc_dos_metrics.py --work-dir /path/to/workspace
```

See [benchmark/README.md](benchmark/README.md) for the complete evaluation guide.

## Training Guide

### HamGNN Training

The training pipeline for HamGNN consists of two stages: **Data Preprocessing** and **Model Training**.

#### Step 1: Graph Data Generation (Training)

Use `graph_data_gen_mpi.py` to convert raw OpenMX data into NPZ-formatted graph data. A YAML configuration file is required:

```yaml
# graph_data_gen_config.yaml
nao_max: 26
graph_data_save_path: '/path/to/graph_save_dir/train_60a_80k/'
read_openmx_path: '/path/to/HamGNN/utils_openmx/openmx_postprocess/read_openmx'
max_SCF_skip: 1000
scfout_paths: '/path/to/raw_data/train_60a_80k/*'
dat_file_name: 'openmx.dat'
std_file_name: 'openmx.std'
scfout_file_name: 'openmx.scfout'
soc_switch: True
```

Then, process the data in parallel via a SLURM array job (using 100 splits as an example):

```bash
#!/bin/bash
#SBATCH --array=0-99
#SBATCH -n 32

TOTAL_SPLITS=100

python model/HamGNN/utils_openmx/graph_data_gen_mpi.py \
    --config graph_data_gen_config.yaml \
    --workers 32 \
    --batch_size 100 \
    --total_splits $TOTAL_SPLITS \
    --split_index $SLURM_ARRAY_TASK_ID
```

#### Step 2: Convert NPZ to LMDB

Merge the multiple NPZ files generated in the previous step into the LMDB format for efficient training:

```bash
python model/HamGNN/utils_openmx/convert2lmdb.py \
    --input-dir /path/to/graph_save_dir/train_60a_80k/ \
    --output /path/to/graph_save_dir/train_60a_80k/data.lmdb \
    --workers 4 \
    --batch-size 200
```

> **Note**: `--workers` controls the number of parallel processes; reduce this if memory is insufficient (4 is recommended). If `--output` is not specified, it defaults to `<input-dir>/data.lmdb`. The LMDB file is a sparse file; `--map-size-tb` defaults to 10TB, but the actual disk space used depends on the data volume.

#### Step 3: Training

Modify the training configuration file `config.yaml` to set data paths and training parameters:

```yaml
dataset_params:
  train_data_path: /path/to/train_60a_80k/data.lmdb
  val_data_path: /path/to/val_60a/data.lmdb
  test_data_path: /path/to/test_60a/data.lmdb
  data_format: lmdb
  batch_size: 1
  num_workers: 1

optim_params:
  lr: 0.001
  max_epochs: 100
  warmup_steps: 10
  accumulation_steps: 4           # Number of gradient accumulation steps
  checkpoint_every_n_steps: 1000

output_nets:
  HamGNN_out:
    ham_type: openmx
    nao_max: 26
    soc_switch: True

setup:
  num_gpus: 8          # Number of GPUs to use
  stage: fit           # fit: training; test: inference
  precision: 32
```

Start multi-GPU DDP training:

```bash
HamGNN2.0 --config config.yaml
```

> The model supports DDP multi-GPU parallel training (handling NCCL communication via CustomDDPPlugin), warmup learning rate scheduling, and gradient accumulation. Training logs and checkpoints will be saved in the directory specified by `profiler_params.train_dir`.

#### HamGNN Inference (Multi-GPU Parallel)

In the inference stage, use `graph_data_gen_mul_npz.py` to generate **a separate NPZ file for each structure** (unlike the batch merging in the training stage). Then, perform predictions using the multi-GPU parallel script:

```bash
# 1. Generate graph data for inference (one NPZ per structure)
python model/HamGNN/utils_openmx/graph_data_gen_mul_npz.py \
    --config test_graph_data_gen.yaml \
    --workers 32 \
    --total_splits 100 \
    --split_index $SLURM_ARRAY_TASK_ID

# 2. Generate task_list.txt (list of structure names)
cd /path/to/npz_data
ls -F | grep / | tr -d / > ../task_list.txt

# 3. Multi-GPU parallel inference (using 8 GPUs as an example)
# The script will automatically distribute tasks across the GPUs
bash run_predict.sh
```

The inference script generates an independent YAML configuration for each structure and calls HamGNN for prediction. The results are saved in NPY format.

---

### DeepH Training

DeepH training and data conversion are based on [DeepH-dock](https://github.com/kYangLi/DeepH-dock).

#### Step 1: Data Preparation

Use the `dock` CLI tool to convert OpenMX calculation data into the DeepH format:

```bash
# Convert raw OpenMX data to DeepH format
dock convert openmx to-deeph ./openmx_calculations ./dft -p 2
```

The converted directory structure:

```
inputs/
  |- dft/
      |- <structure_name>/
          |- POSCAR           # Structure file
          |- info.json        # Metadata (elements, orbital info, etc.)
          |- overlap.h5       # Overlap matrix
          |- hamiltonian.h5   # Hamiltonian
```

For detailed instructions, please refer to the [DeepH-dock Data Preparation Documentation](https://deeph-pack-docs.readthedocs.io/en/latest/core_workflows/data_preparation.html).

#### Step 2: Training

Prepare the TOML configuration file and start training:

```toml
# train.toml
[system]
device = "gpu*8"          # Use 8 GPUs
float_type = "fp32"

[data]
inputs_dir = "./inputs"   # Contains the dft/ subdirectory
outputs_dir = "./outputs"

[data.graph]
dataset_name = "UniHam_80k"
graph_type = "HS"
storage_type = "memory"   # Use "disk" for large datasets

[model]
net_type = "eagle"        # High-precision architecture (~5M parameters)
target_type = "H"
loss_type = "mae"

[process.train]
max_epoch = 10000

[process.train.dataloader]
batch_size = 100
train_size = 70000
validate_size = 8000
test_size = 2000

[process.train.optimizer]
type = "adamw"
init_learning_rate = 1E-3
```

```bash
deeph-train train.toml
```

> **Special Note on 80k Data Training**: Because the current version of DeepH can temporarily only process about 10,000 structures at a time, we use a **batched round-robin strategy** for the full 80,000-structure training. In each epoch, the 80k dataset is partitioned into 8 disjoint subsets, sequentially randomly selecting about 8,000 structures to ensure full coverage without overlap. Along with roughly 2,000 validation structures (totaling ~10,000), these are trained sequentially. Continuous training is enabled via the `[process.train.continued]` configuration:

```toml
[process.train.continued]
enable = true
new_training_data = true
new_optimizer = false
previous_output_dir = "/path/to/previous_output"
load_model_type = "latest"
```

Training progress can be monitored in real-time through the log file:

```bash
tail -f outputs/<timestamp>/deepx.log
```

## Data Format

### OpenMX SCF Output (`openmx.scfout`)

Binary format containing:
- Crystal structure (lattice vectors, atomic positions)
- Hamiltonian matrix elements in the OpenMX basis
- Neighbor list and cell shift information
- Spin-orbit coupling information

### DeepH H5 Format (`hamiltonian.h5`)

HDF5 format with datasets:
- `atom_pairs`: (N, 5) array — [shift_i, shift_j, shift_k, atom_i, atom_j]
- `chunk_shapes`: (N, 2) array — orbital dimensions per block
- `chunk_boundaries`: (N+1,) array — cumulative boundaries
- `entries`: flattened complex128 Hamiltonian entries

### HamGNN NPY Format

NumPy array of shape `(2*num_edges, (2*nao_max)^2)` where the first half contains real parts and the second half contains imaginary parts. Each row is a flattened `(2*nao_max, 2*nao_max)` spinor block.

## Code Modifications

For details on how the original HamGNN code was modified to support the UniHam dataset (DDP training, MultiLMDB data loading, SOC inference, etc.), see [model/hamgnn_modifications/README.md](model/hamgnn_modifications/README.md).

## Citation

If you use this dataset or benchmark in your research, please cite:

```bibtex
@article{uniham2025,
  title={UniHam: A Large-Scale SOC-Complete Dataset and Benchmark for Hamiltonian Learning in Materials},
  author={...},
  journal={...},
  year={2025}
}
```

## Acknowledgments & Open Source Licenses

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)**. 

We would like to acknowledge and express our gratitude to the authors of the following excellent open-source projects, whose code has been integrated, modified, or referenced in this repository:

* **[HamGNN](https://github.com/QuantumLab-ZY/HamGNN.git)**
  * **Author:** QuantumLab-ZY
  * **License:** GNU General Public License v3.0 (GPL-3.0)
  * **Notes:** We have incorporated and potentially modified source code from this repository.

* **[DeepH-dock](https://github.com/kYangLi/DeepH-dock.git)**
  * **Author:** kYangLi
  * **License:** [GPL-3.0] 
  * **Notes:** We have incorporated and potentially modified source code from this repository.

Please refer to the `LICENSE` file in the root directory for the full terms of the GPL-3.0 license.
