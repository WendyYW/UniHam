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
│   │   └── checkpoint.ckpt           # HamGNN pretrained weights (80k data)
│   └── deeph/
│       └── model/                    # DeepH pretrained model
│
└── benchmark/                         # Benchmark evaluation pipeline
    ├── hamiltonian_mae/              # Hamiltonian MAE evaluation
    ├── format_convert/               # NPY → H5 format conversion
    └── band_dos_eval/                # Band structure & DOS evaluation
```

## Dataset

The full UniHam dataset contains **80,000+** structures for training and **2,001** structures for testing. Due to size constraints, this repository includes **100 example structures** from the test set.

**Full dataset download**: The complete dataset will be available on [Zenodo/Hugging Face] (link to be added).

Each structure directory contains:
| File | Description |
|------|-------------|
| `openmx.dat` | OpenMX input configuration |
| `openmx.out` | OpenMX calculation output with orbital/structure info |
| `openmx.scfout` | Binary SCF output containing Hamiltonian matrices |
| `openmx.std` | Standard output log |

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

HamGNN 的训练流程包括 **数据预处理** 和 **模型训练** 两个阶段。

#### Step 1: Graph Data Generation (Training)

使用 `graph_data_gen_mpi.py` 将 OpenMX 原始数据转换为 NPZ 格式的图数据。需要准备一个 YAML 配置文件：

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

然后通过 SLURM array job 并行处理（以 100 个分片为例）：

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

将上一步生成的多个 NPZ 文件合并为 LMDB 格式，以便高效训练：

```bash
python model/HamGNN/utils_openmx/convert2lmdb.py \
    --input-dir /path/to/graph_save_dir/train_60a_80k/ \
    --output /path/to/graph_save_dir/train_60a_80k/data.lmdb \
    --workers 4 \
    --batch-size 200
```

> **注意**：`--workers` 控制并行进程数，内存不足时应降低（建议 4）。`--output` 不指定时默认为 `<input-dir>/data.lmdb`。LMDB 文件为稀疏文件，`--map-size-tb` 默认 10TB，实际占用空间取决于数据量。

#### Step 3: Training

修改训练配置文件 `config.yaml`，设置数据路径和训练参数：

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
  accumulation_steps: 4           # 梯度累积步数
  checkpoint_every_n_steps: 1000

output_nets:
  HamGNN_out:
    ham_type: openmx
    nao_max: 26
    soc_switch: True

setup:
  num_gpus: 8          # 使用的 GPU 数量
  stage: fit           # fit: 训练; test: 推理
  precision: 32
```

启动多卡 DDP 训练：

```bash
HamGNN2.0 --config config.yaml
```

> 模型支持 DDP 多卡并行训练（通过 CustomDDPPlugin 处理 NCCL 通信）、warmup 学习率调度、梯度累积等功能。训练日志和 checkpoint 会保存在 `profiler_params.train_dir` 指定的目录中。

#### HamGNN Inference (Multi-GPU Parallel)

推理阶段使用 `graph_data_gen_mul_npz.py` 生成**每个结构单独的 NPZ 文件**（区别于训练阶段的批量合并），然后通过多 GPU 并行脚本进行预测：

```bash
# 1. 生成推理用图数据（每个结构一个 NPZ）
python model/HamGNN/utils_openmx/graph_data_gen_mul_npz.py \
    --config test_graph_data_gen.yaml \
    --workers 32 \
    --total_splits 100 \
    --split_index $SLURM_ARRAY_TASK_ID

# 2. 生成 task_list.txt（结构名称列表）
cd /path/to/npz_data
ls -F | grep / | tr -d / > ../task_list.txt

# 3. 多 GPU 并行推理（以 8 GPU 为例）
# 脚本会自动分配任务到各 GPU
bash run_predict.sh
```

推理脚本为每个结构生成独立 YAML 配置并调用 HamGNN 预测，结果以 NPY 格式保存。

---

### DeepH Training

DeepH 基于 [DeepH-dock](https://github.com/kYangLi/DeepH-dock) 进行数据转换和训练。

#### Step 1: Data Preparation

使用 `dock` CLI 工具将 OpenMX 计算数据转换为 DeepH 格式：

```bash
# 将 OpenMX 原始数据转换为 DeepH 格式
dock convert openmx to-deeph ./openmx_calculations ./dft -p 2
```

转换后的目录结构：

```
inputs/
  |- dft/
      |- <structure_name>/
          |- POSCAR           # 结构文件
          |- info.json        # 元数据（元素、轨道信息等）
          |- overlap.h5       # 重叠矩阵
          |- hamiltonian.h5   # 哈密顿量
```

详细说明请参考 [DeepH-dock 数据准备文档](https://deeph-pack-docs.readthedocs.io/en/latest/core_workflows/data_preparation.html)。

#### Step 2: Training

准备 TOML 配置文件并启动训练：

```toml
# train.toml
[system]
device = "gpu*8"          # 使用 8 块 GPU
float_type = "fp32"

[data]
inputs_dir = "./inputs"   # 包含 dft/ 子目录
outputs_dir = "./outputs"

[data.graph]
dataset_name = "UniHam_80k"
graph_type = "HS"
storage_type = "memory"   # 数据量大时使用 "disk"

[model]
net_type = "eagle"        # 高精度架构（~5M 参数）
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

> **关于 80k 数据训练的特别说明**：由于当前使用的 DeepH 版本暂时只能支持一次处理约 10,000 个结构的数据，因此在 80,000 结构的完整训练中，我们采用**分批轮训策略**：每一轮（epoch）从 80k 数据中分 8 次、不重不漏地随机选取约 8,000 个结构，再加上约 2,000 个验证数据（合计 ~10,000），依次进行训练。通过 `[process.train.continued]` 配置实现续训：

```toml
[process.train.continued]
enable = true
new_training_data = true
new_optimizer = false
previous_output_dir = "/path/to/previous_output"
load_model_type = "latest"
```

训练进度可通过日志文件实时监控：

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

## License

This project is licensed under the terms specified in the [LICENSE](LICENSE) file.
