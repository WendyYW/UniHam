# UniHam Benchmark Evaluation

This directory contains the complete benchmark evaluation pipeline for comparing predicted Hamiltonians against ground-truth DFT results. The evaluation covers three aspects:

1. **Hamiltonian MAE** — Direct comparison of Hamiltonian matrix elements
2. **Band Structure** — Energy band comparison metrics
3. **Density of States (DOS)** — DOS comparison near the Fermi level

## Prerequisites

### Python Dependencies

```bash
pip install -r requirements.txt
```

### DeepH `dock` Tool

Steps 2-4 of the band/DOS evaluation require the `dock` command-line tool from the DeepH package. See `model/DeepH/README.md` for installation instructions.

Verify installation:
```bash
dock compute eigen --help
```

## Pipeline Overview

```
DFT Data (OpenMX)
    │
    ├── HamGNN Inference ──→ NPY predictions
    │                            │
    │                    Format Conversion (NPY → H5)
    │                            │
    │                            ▼
    ├── Ground Truth H5 ◄── Hamiltonian MAE Evaluation
    │                            │
    │                            ▼
    └── Prepare Workspace ──→ Fermi Energy ──→ DOS ──→ Band Structure
                                                │           │
                                                ▼           ▼
                                          DOS Metrics   Band Metrics
```

## Module 1: Hamiltonian MAE (`hamiltonian_mae/`)

Direct comparison of predicted vs. ground-truth Hamiltonian matrices in H5 format.

### Usage

```bash
# Batch comparison
python hamiltonian_mae/batch_compare_h5_mae.py \
    --pred-dir /path/to/predicted_h5 \
    --ref-dir /path/to/ground_truth_h5 \
    --output results.csv \
    --workers 64

# Compute averages from CSV
python hamiltonian_mae/cal_h5_mae_avg.py --csv results.csv
```

### Output

CSV file with columns:
- `structure`: Structure name
- `MAE_real(eV)`: MAE of real part of Hamiltonian
- `MAE_imag(eV)`: MAE of imaginary part of Hamiltonian
- `val_loss(eV)`: Average of real and imaginary MAE

## Module 2: Format Conversion (`format_convert/`)

Convert HamGNN NPY predictions to DeepH H5 format, required for band/DOS evaluation.

### Usage

```bash
# Batch conversion
python format_convert/batch_convert_npy_to_h5.py \
    --pred-dir /path/to/hamgnn_predictions \
    --deeph-ref-dir /path/to/deeph_reference \
    --graph-data-dir /path/to/graph_data \
    --output-dir /path/to/output_h5 \
    --converter-script format_convert/npy_to_deeph_h5.py \
    --workers 64

# Single file conversion
python format_convert/npy_to_deeph_h5.py \
    --npy /path/to/prediction.npy \
    --deeph-ref /path/to/deeph_reference_dir \
    --graph-data /path/to/graph_data_dir \
    --output hamiltonian_pred.h5
```

## Module 3: Band & DOS Evaluation (`band_dos_eval/`)

Complete evaluation pipeline using DeepH's `dock` tool to compute band structures and DOS from predicted Hamiltonians.

### Step 0: Extract Occupation Numbers

```bash
python band_dos_eval/step0_get_occupation.py \
    --data-dir /path/to/raw_data \
    --output occupation_list.txt \
    --workers 64
```

Parses OpenMX `.out` files to extract "Number of States" for each structure.

### Step 1: Prepare Evaluation Workspace

```bash
python band_dos_eval/step1_prepare_data.py \
    --occupation-file occupation_list.txt \
    --gt-dir /path/to/ground_truth_deeph \
    --pred-dir /path/to/predicted_h5 \
    --work-dir /path/to/workspace \
    --workers 64
```

Creates a workspace directory structure:
```
workspace/
└── <structure_name>/
    ├── gt/           # Ground truth: info.json, POSCAR, overlap.h5, hamiltonian.h5
    └── pred/         # Prediction: info.json, POSCAR, overlap.h5, hamiltonian.h5
```

### Step 2: Calculate Fermi Energy

```bash
python band_dos_eval/step2_calc_fermi.py \
    --work-dir /path/to/workspace \
    --kp-density 0.1 \
    --parallel 32
```

Runs `dock compute eigen find-fermi` for both GT and predicted Hamiltonians. Updates `info.json` with computed Fermi energy.

### Step 3: Calculate DOS

```bash
python band_dos_eval/step3_calc_dos.py \
    --work-dir /path/to/workspace \
    --method tetrahedron \
    --energy-window -10.0 10.0 \
    --energy-num 1001 \
    --parallel 64
```

Runs `dock compute eigen calc-dos` and compares GT vs. predicted DOS.

### Step 4: Calculate Band Structure

```bash
python band_dos_eval/step4_calc_band.py \
    --work-dir /path/to/workspace \
    --energy-window -3.0 3.0 \
    --kpoints-per-path 50 \
    --parallel 64
```

Generates k-paths (using pymatgen KPathSeek), runs `dock compute eigen calc-band`, and compares band structures.

### Compute Final Metrics

```bash
# Band structure metrics (R², slope, normalized MAE, band gap error)
python band_dos_eval/calc_band_metrics.py \
    --work-dir /path/to/workspace \
    --energy-margin 3.0

# DOS metrics near Fermi level (MAE, RMSE, correlation)
python band_dos_eval/calc_dos_metrics.py \
    --work-dir /path/to/workspace \
    --energy-margin 3.0 \
    --workers 64
```

### Band Metrics Output

| Metric | Description |
|--------|-------------|
| R² | Coefficient of determination (linear regression) |
| Slope | Linear regression slope (ideal: 1.0) |
| Intercept | Linear regression intercept (ideal: 0.0 eV) |
| Pearson r | Pearson correlation coefficient |
| Normalized MAE | MAE after standardization |
| Raw MAE | Direct MAE in eV |
| Band Gap Error | Absolute error in predicted band gap |
| Derivative Correlation | Correlation of band curvature |

### DOS Metrics Output

| Metric | Description |
|--------|-------------|
| MAE | Mean absolute error (states/eV) |
| RMSE | Root mean square error |
| Relative MAE | MAE / max(GT DOS) |
| Correlation | Pearson correlation coefficient |
| Peak Energy Error | Error in DOS peak position (eV) |

## Directory Structure

```
benchmark/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── hamiltonian_mae/
│   ├── batch_compare_h5_mae.py       # Batch H5 MAE comparison
│   └── cal_h5_mae_avg.py            # Average MAE from CSV
├── format_convert/
│   ├── batch_convert_npy_to_h5.py   # Batch NPY→H5 conversion
│   └── npy_to_deeph_h5.py          # Core NPY→H5 converter
└── band_dos_eval/
    ├── step0_get_occupation.py       # Extract occupation numbers
    ├── step1_prepare_data.py         # Prepare evaluation workspace
    ├── step2_calc_fermi.py           # Calculate Fermi energy
    ├── step3_calc_dos.py             # Calculate DOS
    ├── step4_calc_band.py            # Calculate band structure
    ├── calc_band_metrics.py          # Band evaluation metrics
    └── calc_dos_metrics.py           # DOS evaluation metrics
```
