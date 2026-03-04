"""
calc_dos_metrics.py - Calculate DOS (Density of States) evaluation metrics near Fermi level.

Compares ground-truth and predicted DOS from dos.h5 files using an energy window
consistent with band metrics [VBM - margin, CBM + margin].  VBM/CBM are determined
from the corresponding band.h5 files.

Computes MAE, RMSE, max absolute error, relative MAE, relative RMSE,
Pearson correlation, and peak energy error.

Expected directory layout under --work-dir:
    <work_dir>/
        <structure_name>/
            gt/
                band.h5   (ground-truth band structure, for VBM/CBM reference)
                dos.h5    (ground-truth DOS)
            pred/
                band.h5   (predicted band structure)
                dos.h5    (predicted DOS)

The dos.h5 file should contain:
    - energy / Energy / energies: 1D array of energy grid (relative to Fermi)
    - dos / DOS / total_dos: 1D array of DOS values

Usage:
    python calc_dos_metrics.py --work-dir /path/to/work_dir --energy-margin 3.0 --workers 64
"""

import argparse
import json
import math
import os
import warnings
from functools import partial
from multiprocessing import Pool

import h5py
import numpy as np
from scipy.stats import pearsonr


# ---------------------------------------------------------------------------
# Band data loading (shared logic with calc_band_metrics.py)
# ---------------------------------------------------------------------------

def load_band_data(band_h5_path):
    """
    Read a band.h5 file and return its contents as a dictionary.

    Args:
        band_h5_path: Path to the band.h5 file.

    Returns:
        Dictionary with keys: band_data, fermi_energy_eV, band_gap, is_metal.
    """
    with h5py.File(band_h5_path, "r") as f:
        band_data = f["band_data"][:]
        fermi_energy_eV = float(f["fermi_energy_eV"][()])
        band_gap = float(f["band_gap"][()])
        is_metal = bool(f["is_metal"][()])
    return {
        "band_data": band_data,
        "fermi_energy_eV": fermi_energy_eV,
        "band_gap": band_gap,
        "is_metal": is_metal,
    }


def find_vbm_cbm(band_data, is_metal):
    """
    Find VBM and CBM from band data that is already shifted relative to Fermi level.

    For metals, VBM = CBM = 0.0 (Fermi level).
    For insulators/semiconductors, VBM is the maximum of all bands below 0,
    and CBM is the minimum of all bands above 0.

    Args:
        band_data: ndarray of shape (n_kpoints, n_bands), energies relative to Fermi.
        is_metal: Boolean flag indicating whether the system is metallic.

    Returns:
        Tuple of (vbm, cbm) in eV relative to Fermi level.
    """
    if is_metal:
        return 0.0, 0.0

    below_fermi = band_data[band_data <= 0.0]
    above_fermi = band_data[band_data > 0.0]

    if below_fermi.size == 0 or above_fermi.size == 0:
        warnings.warn("Cannot determine VBM/CBM: no bands found below/above Fermi level.")
        return 0.0, 0.0

    vbm = float(np.max(below_fermi))
    cbm = float(np.min(above_fermi))
    return vbm, cbm


# ---------------------------------------------------------------------------
# DOS data loading and processing
# ---------------------------------------------------------------------------

def load_dos_data(data_path):
    """
    Read a dos.h5 file, supporting multiple key naming conventions.

    Tries the following key names:
        Energy: "energy", "Energy", "energies"
        DOS:    "dos", "DOS", "total_dos"

    Args:
        data_path: Path to the dos.h5 file.

    Returns:
        Tuple of (energy, dos) as 1D numpy arrays, or (None, None) on failure.
    """
    energy_keys = ["energy", "Energy", "energies"]
    dos_keys = ["dos", "DOS", "total_dos"]

    try:
        with h5py.File(data_path, "r") as f:
            available_keys = list(f.keys())

            energy = None
            for key in energy_keys:
                if key in f:
                    energy = f[key][:]
                    break

            dos = None
            for key in dos_keys:
                if key in f:
                    dos = f[key][:]
                    break

            if energy is None:
                print(f"[WARNING] No energy key found in {data_path}. "
                      f"Available keys: {available_keys}. Tried: {energy_keys}")
                return None, None

            if dos is None:
                print(f"[WARNING] No DOS key found in {data_path}. "
                      f"Available keys: {available_keys}. Tried: {dos_keys}")
                return None, None

            # Flatten in case of multi-dimensional arrays
            energy = energy.flatten()
            dos = dos.flatten()

            return energy, dos

    except Exception as e:
        print(f"[ERROR] Failed to read {data_path}: {e}")
        return None, None


def trim_dos_to_window(energy, dos, e_min, e_max):
    """
    Trim DOS data to a specified energy window [e_min, e_max].

    Args:
        energy: 1D array of energy values.
        dos: 1D array of DOS values.
        e_min: Lower bound of energy window.
        e_max: Upper bound of energy window.

    Returns:
        Tuple of (trimmed_energy, trimmed_dos) as 1D arrays.
    """
    mask = (energy >= e_min) & (energy <= e_max)
    return energy[mask], dos[mask]


def calc_dos_metrics(gt_energy, gt_dos, pred_energy, pred_dos):
    """
    Calculate DOS evaluation metrics.

    If the energy grids differ, the predicted DOS is interpolated onto the
    ground-truth energy grid.

    Metrics computed:
        - mae: Mean Absolute Error
        - rmse: Root Mean Squared Error
        - max_abs_error: Maximum Absolute Error
        - relative_mae: MAE / mean(|gt_dos|)
        - relative_rmse: RMSE / mean(|gt_dos|)
        - pearson_r: Pearson correlation coefficient
        - peak_energy_error: |E_peak_gt - E_peak_pred| in eV

    Args:
        gt_energy: 1D array of ground-truth energy grid.
        gt_dos: 1D array of ground-truth DOS.
        pred_energy: 1D array of predicted energy grid.
        pred_dos: 1D array of predicted DOS.

    Returns:
        Dictionary of metric values.
    """
    # Interpolate pred DOS onto gt energy grid if grids differ
    if not np.array_equal(gt_energy, pred_energy):
        pred_dos_interp = np.interp(gt_energy, pred_energy, pred_dos)
    else:
        pred_dos_interp = pred_dos.copy()

    diff = gt_dos - pred_dos_interp
    abs_diff = np.abs(diff)

    mae = float(np.mean(abs_diff))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    max_abs_error = float(np.max(abs_diff))

    gt_mean_abs = np.mean(np.abs(gt_dos))
    if gt_mean_abs > 1e-12:
        relative_mae = mae / gt_mean_abs
        relative_rmse = rmse / gt_mean_abs
    else:
        relative_mae = None
        relative_rmse = None

    # Pearson correlation
    if len(gt_dos) >= 2 and np.std(gt_dos) > 1e-12 and np.std(pred_dos_interp) > 1e-12:
        corr, _ = pearsonr(gt_dos, pred_dos_interp)
        pearson_r_val = float(corr)
    else:
        pearson_r_val = None

    # Peak energy error
    gt_peak_idx = np.argmax(gt_dos)
    pred_peak_idx = np.argmax(pred_dos_interp)
    peak_energy_error = float(abs(gt_energy[gt_peak_idx] - gt_energy[pred_peak_idx]))

    return {
        "mae": mae,
        "rmse": rmse,
        "max_abs_error": max_abs_error,
        "relative_mae": float(relative_mae) if relative_mae is not None else None,
        "relative_rmse": float(relative_rmse) if relative_rmse is not None else None,
        "pearson_r": pearson_r_val,
        "peak_energy_error": peak_energy_error,
    }


def process_structure(struct_name, work_dir, energy_margin):
    """
    Process a single structure: load gt/pred band.h5 and dos.h5, compute DOS metrics
    within the energy window [VBM - margin, CBM + margin].

    Args:
        struct_name: Name of the structure subdirectory.
        work_dir: Base working directory.
        energy_margin: Energy margin around VBM/CBM in eV.

    Returns:
        Dictionary of metrics for this structure, or None on failure.
    """
    gt_band_path = os.path.join(work_dir, struct_name, "gt", "band.h5")
    pred_band_path = os.path.join(work_dir, struct_name, "pred", "band.h5")
    gt_dos_path = os.path.join(work_dir, struct_name, "gt", "dos.h5")
    pred_dos_path = os.path.join(work_dir, struct_name, "pred", "dos.h5")

    # Check file existence
    for path, label in [(gt_band_path, "GT band.h5"), (gt_dos_path, "GT dos.h5"),
                        (pred_dos_path, "Pred dos.h5")]:
        if not os.path.isfile(path):
            print(f"[WARNING] {label} not found: {path}")
            return None

    # Load band data to get VBM/CBM
    try:
        gt_band = load_band_data(gt_band_path)
    except Exception as e:
        print(f"[ERROR] Failed to load GT band data for {struct_name}: {e}")
        return None

    vbm, cbm = find_vbm_cbm(gt_band["band_data"], gt_band["is_metal"])
    e_min = vbm - energy_margin
    e_max = cbm + energy_margin

    # Load DOS data
    gt_energy, gt_dos = load_dos_data(gt_dos_path)
    pred_energy, pred_dos = load_dos_data(pred_dos_path)

    if gt_energy is None or pred_energy is None:
        return None

    # Trim to energy window
    gt_energy_w, gt_dos_w = trim_dos_to_window(gt_energy, gt_dos, e_min, e_max)
    pred_energy_w, pred_dos_w = trim_dos_to_window(pred_energy, pred_dos, e_min, e_max)

    if len(gt_energy_w) == 0 or len(pred_energy_w) == 0:
        print(f"[WARNING] No DOS data in energy window for {struct_name}")
        return None

    # Calculate metrics
    metrics = calc_dos_metrics(gt_energy_w, gt_dos_w, pred_energy_w, pred_dos_w)

    result = {
        "structure": struct_name,
        "is_metal": gt_band["is_metal"],
        "vbm": vbm,
        "cbm": cbm,
        "energy_window": [e_min, e_max],
        "n_energy_points_gt": len(gt_energy_w),
        "n_energy_points_pred": len(pred_energy_w),
    }
    result.update(metrics)
    return result


def get_all_structures(work_dir):
    """
    List all structure names that have both gt/ and pred/ subdirectories.

    Args:
        work_dir: Base working directory.

    Returns:
        Sorted list of structure directory names.
    """
    structures = []
    if not os.path.isdir(work_dir):
        print(f"[ERROR] Work directory does not exist: {work_dir}")
        return structures

    for name in sorted(os.listdir(work_dir)):
        struct_dir = os.path.join(work_dir, name)
        if not os.path.isdir(struct_dir):
            continue
        gt_dir = os.path.join(struct_dir, "gt")
        pred_dir = os.path.join(struct_dir, "pred")
        if os.path.isdir(gt_dir) and os.path.isdir(pred_dir):
            structures.append(name)

    return structures


def sanitize_for_json(obj):
    """
    Recursively sanitize an object for JSON serialization.
    Replaces NaN and Inf with None (null in JSON).

    Args:
        obj: Object to sanitize (dict, list, float, etc.).

    Returns:
        Sanitized object.
    """
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    elif isinstance(obj, np.floating):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist())
    elif isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Calculate DOS evaluation metrics (MAE, RMSE, max error, relative errors, "
            "Pearson correlation, peak energy error) near Fermi level by comparing "
            "gt/ and pred/ dos.h5 files.  Energy window is [VBM - margin, CBM + margin] "
            "determined from band.h5."
        )
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        required=True,
        help="Working directory containing structure subdirectories with gt/ and pred/ folders.",
    )
    parser.add_argument(
        "--energy-margin",
        type=float,
        default=3.0,
        help="Energy margin around VBM/CBM in eV for DOS evaluation window (default: 3.0).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=64,
        help="Number of parallel worker processes (default: 64).",
    )
    args = parser.parse_args()

    structures = get_all_structures(args.work_dir)
    print(f"Found {len(structures)} structures in {args.work_dir}")

    if not structures:
        print("[ERROR] No valid structures found. Exiting.")
        return

    # Process structures in parallel
    func = partial(process_structure, work_dir=args.work_dir, energy_margin=args.energy_margin)
    with Pool(processes=args.workers) as pool:
        results_raw = pool.map(func, structures)

    all_results = [r for r in results_raw if r is not None]
    print(f"\nSuccessfully processed {len(all_results)}/{len(structures)} structures.\n")

    if not all_results:
        print("[ERROR] No results to summarize.")
        return

    # Separate metals and non-metals
    metal_results = [r for r in all_results if r["is_metal"]]
    nonmetal_results = [r for r in all_results if not r["is_metal"]]

    def collect_metric(results, key):
        return [r[key] for r in results if r.get(key) is not None]

    def print_stats(label, results):
        print(f"\n{'=' * 80}")
        print(f"{label} ({len(results)} structures)")
        print(f"{'=' * 80}")

        mae_vals = collect_metric(results, "mae")
        rmse_vals = collect_metric(results, "rmse")
        max_err_vals = collect_metric(results, "max_abs_error")
        rel_mae_vals = collect_metric(results, "relative_mae")
        rel_rmse_vals = collect_metric(results, "relative_rmse")
        pearson_vals = collect_metric(results, "pearson_r")
        peak_err_vals = collect_metric(results, "peak_energy_error")

        if mae_vals:
            print(f"  MAE:                mean={np.mean(mae_vals):.6f}  std={np.std(mae_vals):.6f}  "
                  f"median={np.median(mae_vals):.6f}  min={np.min(mae_vals):.6f}  max={np.max(mae_vals):.6f}")
        if rmse_vals:
            print(f"  RMSE:               mean={np.mean(rmse_vals):.6f}  std={np.std(rmse_vals):.6f}  "
                  f"median={np.median(rmse_vals):.6f}  min={np.min(rmse_vals):.6f}  max={np.max(rmse_vals):.6f}")
        if max_err_vals:
            print(f"  Max Abs Error:      mean={np.mean(max_err_vals):.6f}  std={np.std(max_err_vals):.6f}  "
                  f"median={np.median(max_err_vals):.6f}  min={np.min(max_err_vals):.6f}  max={np.max(max_err_vals):.6f}")
        if rel_mae_vals:
            print(f"  Relative MAE:       mean={np.mean(rel_mae_vals):.6f}  std={np.std(rel_mae_vals):.6f}  "
                  f"median={np.median(rel_mae_vals):.6f}  min={np.min(rel_mae_vals):.6f}  max={np.max(rel_mae_vals):.6f}")
        if rel_rmse_vals:
            print(f"  Relative RMSE:      mean={np.mean(rel_rmse_vals):.6f}  std={np.std(rel_rmse_vals):.6f}  "
                  f"median={np.median(rel_rmse_vals):.6f}  min={np.min(rel_rmse_vals):.6f}  max={np.max(rel_rmse_vals):.6f}")
        if pearson_vals:
            print(f"  Pearson r:          mean={np.mean(pearson_vals):.6f}  std={np.std(pearson_vals):.6f}  "
                  f"median={np.median(pearson_vals):.6f}  min={np.min(pearson_vals):.6f}  max={np.max(pearson_vals):.6f}")
        if peak_err_vals:
            print(f"  Peak Energy Error:  mean={np.mean(peak_err_vals):.6f}  std={np.std(peak_err_vals):.6f}  "
                  f"median={np.median(peak_err_vals):.6f}  min={np.min(peak_err_vals):.6f}  max={np.max(peak_err_vals):.6f}")

    # Print statistics
    print_stats("OVERALL STATISTICS", all_results)

    if metal_results:
        print_stats("METAL STATISTICS", metal_results)

    if nonmetal_results:
        print_stats("NON-METAL STATISTICS", nonmetal_results)

    # ---- Save summary JSON ----
    mae_vals = collect_metric(all_results, "mae")
    rmse_vals = collect_metric(all_results, "rmse")
    rel_mae_vals = collect_metric(all_results, "relative_mae")
    pearson_vals = collect_metric(all_results, "pearson_r")
    peak_err_vals = collect_metric(all_results, "peak_energy_error")

    summary = {
        "energy_margin_eV": args.energy_margin,
        "total_structures": len(structures),
        "successful_structures": len(all_results),
        "n_metals": len(metal_results),
        "n_nonmetals": len(nonmetal_results),
        "overall": {
            "mae_mean": float(np.mean(mae_vals)) if mae_vals else None,
            "mae_std": float(np.std(mae_vals)) if mae_vals else None,
            "rmse_mean": float(np.mean(rmse_vals)) if rmse_vals else None,
            "relative_mae_mean": float(np.mean(rel_mae_vals)) if rel_mae_vals else None,
            "pearson_r_mean": float(np.mean(pearson_vals)) if pearson_vals else None,
            "peak_energy_error_mean": float(np.mean(peak_err_vals)) if peak_err_vals else None,
        },
        "per_structure": all_results,
    }

    summary = sanitize_for_json(summary)
    output_json = os.path.join(args.work_dir, "dos_metrics_summary.json")
    with open(output_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {output_json}")


if __name__ == "__main__":
    main()
