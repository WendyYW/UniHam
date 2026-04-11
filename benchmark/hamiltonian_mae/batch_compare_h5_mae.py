#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
batch_compare_h5_mae.py -- Batch compute Hamiltonian MAE between predicted and
reference H5 files.

Description:
  Iterates over structure subdirectories shared between the prediction and
  reference directories, compares Hamiltonian matrices per structure, and
  computes real-part MAE, imaginary-part MAE, and
  val_loss = (MAE_real + MAE_imag) / 2.
  Outputs a per-structure CSV file and prints summary statistics.

Usage example:
  python batch_compare_h5_mae.py \
      --pred-dir /path/to/predictions \
      --ref-dir  /path/to/benchmark \
      --output   /path/to/result.csv \
      --workers 32 --limit 0
"""

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import numpy as np

# ---------------------------------------------------------------------------
# Constants: possible prediction filenames and the reference filename
# ---------------------------------------------------------------------------
PRED_FILENAMES = ["hamiltonian_pred.h5", "prediction_hamiltonian.h5"]
BM_FILENAME = "hamiltonian.h5"


# ---------------------------------------------------------------------------
# Core computation function
# ---------------------------------------------------------------------------
def compute_mae_one_structure(struct_name: str,
                              pred_dir: str,
                              bm_dir: str) -> dict:
    """Compute the Hamiltonian MAE for a single structure.

    Parameters
    ----------
    struct_name : str
        Name of the structure subdirectory.
    pred_dir : str
        Top-level directory containing predicted H5 files.
    bm_dir : str
        Top-level directory containing reference H5 files.

    Returns
    -------
    dict
        Dictionary containing structure, MAE_real, MAE_imag, val_loss;
        includes an error field if something went wrong.
    """
    result = {"structure": struct_name}

    # Locate prediction file
    pred_h5_path = None
    for fname in PRED_FILENAMES:
        candidate = os.path.join(pred_dir, struct_name, fname)
        if os.path.isfile(candidate):
            pred_h5_path = candidate
            break
    if pred_h5_path is None:
        result["error"] = "Prediction H5 file does not exist"
        return result

    # Locate reference file
    bm_h5_path = os.path.join(bm_dir, struct_name, BM_FILENAME)
    if not os.path.isfile(bm_h5_path):
        result["error"] = "Reference H5 file does not exist"
        return result

    try:
        with h5py.File(pred_h5_path, "r") as pred_f, \
             h5py.File(bm_h5_path, "r") as bm_f:

            all_abs_real = []
            all_abs_imag = []

            # Iterate over all atom_pair keys in the reference file
            for key in bm_f.keys():
                if key not in pred_f:
                    continue

                bm_data = bm_f[key][()]       # numpy array
                pred_data = pred_f[key][()]

                if bm_data.shape != pred_data.shape:
                    result["error"] = (
                        f"Shape mismatch: key={key}, "
                        f"pred={pred_data.shape}, bm={bm_data.shape}"
                    )
                    return result

                # Real and imaginary part errors
                diff_real = np.abs(pred_data.real - bm_data.real)
                diff_imag = np.abs(pred_data.imag - bm_data.imag)

                all_abs_real.append(diff_real.ravel())
                all_abs_imag.append(diff_imag.ravel())

            if not all_abs_real:
                result["error"] = "No matching atom_pair keys found"
                return result

            mae_real = float(np.mean(np.concatenate(all_abs_real)))
            mae_imag = float(np.mean(np.concatenate(all_abs_imag)))
            val_loss = (mae_real + mae_imag) / 2.0

            result["MAE_real"] = mae_real
            result["MAE_imag"] = mae_imag
            result["val_loss"] = val_loss

    except Exception as exc:
        result["error"] = str(exc)

    return result


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Batch compute Hamiltonian MAE between predicted and reference H5 files"
    )
    parser.add_argument(
        "--pred-dir", required=True,
        help="Top-level directory containing predicted H5 files"
    )
    parser.add_argument(
        "--ref-dir", required=True,
        help="Top-level directory containing reference H5 files"
    )
    parser.add_argument(
        "--output", required=True,
        help="Output CSV file path"
    )
    parser.add_argument(
        "--workers", type=int, default=64,
        help="Number of parallel processes (default: 64)"
    )
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Only process the first N structures; 0 means all (default: 0)"
    )
    args = parser.parse_args()

    pred_dir = os.path.abspath(args.pred_dir)
    bm_dir = os.path.abspath(args.ref_dir)
    output_csv = args.output
    workers = args.workers
    limit = args.limit

    # Validate that directories exist
    if not os.path.isdir(pred_dir):
        print(f"[ERROR] Prediction directory not found: {pred_dir}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isdir(bm_dir):
        print(f"[ERROR] Reference directory not found: {bm_dir}", file=sys.stderr)
        sys.exit(1)

    # Get all structure subdirectories from the reference directory
    struct_names = sorted([
        d for d in os.listdir(bm_dir)
        if os.path.isdir(os.path.join(bm_dir, d))
    ])

    if limit > 0:
        struct_names = struct_names[:limit]

    total = len(struct_names)
    print(f"Found {total} structures, computing in parallel with {workers} workers ...")

    # Parallel computation
    results = []
    errors = []
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(
                compute_mae_one_structure, name, pred_dir, bm_dir
            ): name
            for name in struct_names
        }

        for i, future in enumerate(as_completed(future_map), start=1):
            res = future.result()
            if "error" in res:
                errors.append(res)
            else:
                results.append(res)

            if i % 200 == 0 or i == total:
                elapsed = time.time() - t0
                print(f"  Progress: {i}/{total}  Elapsed: {elapsed:.1f}s")

    # Write CSV
    fieldnames = ["structure", "MAE_real(eV)", "MAE_imag(eV)", "val_loss(eV)"]
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in sorted(results, key=lambda x: x["structure"]):
            writer.writerow({
                "structure": r["structure"],
                "MAE_real(eV)": r["MAE_real"],
                "MAE_imag(eV)": r["MAE_imag"],
                "val_loss(eV)": r["val_loss"],
            })

    # Summary statistics
    print(f"\n===== Computation complete =====")
    print(f"Success: {len(results)}  |  Failed: {len(errors)}  |  Total: {total}")
    print(f"Results written to: {output_csv}")

    if results:
        mae_reals = [r["MAE_real"] for r in results]
        mae_imags = [r["MAE_imag"] for r in results]
        val_losses = [r["val_loss"] for r in results]
        print(f"\n--- Summary (eV) ---")
        print(f"MAE_real  mean: {np.mean(mae_reals):.6e}  "
              f"median: {np.median(mae_reals):.6e}")
        print(f"MAE_imag  mean: {np.mean(mae_imags):.6e}  "
              f"median: {np.median(mae_imags):.6e}")
        print(f"val_loss  mean: {np.mean(val_losses):.6e}  "
              f"median: {np.median(val_losses):.6e}")

    if errors:
        print(f"\n--- Failed structures (first 20) ---")
        for e in errors[:20]:
            print(f"  {e['structure']}: {e.get('error', 'unknown error')}")


if __name__ == "__main__":
    main()
