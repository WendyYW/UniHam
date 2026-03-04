"""
calc_band_metrics.py - Calculate comprehensive band structure evaluation metrics.

Compares ground-truth and predicted band structures from band.h5 files.
Computes R-squared, slope, intercept, normalized MAE, band gap error,
and derivative (gradient) correlation within an energy window around
the VBM/CBM.

Expected directory layout under --work-dir:
    <work_dir>/
        <structure_name>/
            gt/
                band.h5   (ground-truth band structure)
            pred/
                band.h5   (predicted band structure)

The band.h5 file should contain:
    - "band_data": array of shape (n_kpoints, n_bands), energies relative to Fermi level
    - "fermi_energy_eV": scalar Fermi energy in eV
    - "band_gap": scalar band gap in eV (0.0 for metals)
    - "is_metal": boolean flag

Usage:
    python calc_band_metrics.py --work-dir /path/to/work_dir --energy-margin 3.0
"""

import argparse
import json
import math
import os
import warnings

import h5py
import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression


def load_band_data(band_h5_path):
    """
    Read a band.h5 file and return its contents as a dictionary.

    Args:
        band_h5_path: Path to the band.h5 file.

    Returns:
        Dictionary with keys: band_data (ndarray, shape [n_kpoints, n_bands]),
        fermi_energy_eV (float), band_gap (float), is_metal (bool).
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

    # Bands below Fermi level (occupied)
    below_fermi = band_data[band_data <= 0.0]
    # Bands above Fermi level (unoccupied)
    above_fermi = band_data[band_data > 0.0]

    if below_fermi.size == 0 or above_fermi.size == 0:
        warnings.warn("Cannot determine VBM/CBM: no bands found below/above Fermi level.")
        return 0.0, 0.0

    vbm = float(np.max(below_fermi))
    cbm = float(np.min(above_fermi))
    return vbm, cbm


def select_bands_in_window(band_data, vbm, cbm, margin):
    """
    Select band data within the energy window [VBM - margin, CBM + margin].

    Only k-points/bands whose energies fall entirely or partially within the window
    are retained. The selection is performed element-wise: all eigenvalues within
    the window are collected as a flat array.

    Args:
        band_data: ndarray of shape (n_kpoints, n_bands).
        vbm: Valence band maximum (relative to Fermi).
        cbm: Conduction band minimum (relative to Fermi).
        margin: Energy margin in eV.

    Returns:
        1D ndarray of eigenvalues within the specified energy window.
    """
    e_min = vbm - margin
    e_max = cbm + margin
    mask = (band_data >= e_min) & (band_data <= e_max)
    return band_data[mask]


def calc_linear_regression_metrics(gt_data, pred_data):
    """
    Calculate linear regression metrics between ground-truth and predicted data.

    Fits a linear model pred = slope * gt + intercept and computes R-squared,
    slope, intercept, and Pearson correlation coefficient.

    Args:
        gt_data: 1D array of ground-truth values.
        pred_data: 1D array of predicted values.

    Returns:
        Dictionary with keys: r_squared, slope, intercept, pearson_r.
        Returns None values if data is insufficient.
    """
    if len(gt_data) < 2 or len(pred_data) < 2:
        return {"r_squared": None, "slope": None, "intercept": None, "pearson_r": None}

    gt = gt_data.reshape(-1, 1)
    pred = pred_data.reshape(-1)

    model = LinearRegression()
    model.fit(gt, pred)

    r_squared = model.score(gt, pred)
    slope = float(model.coef_[0])
    intercept = float(model.intercept_)

    pearson_r_val, _ = pearsonr(gt_data.flatten(), pred_data.flatten())

    return {
        "r_squared": float(r_squared),
        "slope": slope,
        "intercept": intercept,
        "pearson_r": float(pearson_r_val),
    }


def calc_normalized_mae(gt_data, pred_data):
    """
    Calculate normalized MAE after standardizing both gt and pred to zero mean
    and unit variance (based on gt statistics).

    Also returns the raw (un-normalized) MAE.

    Args:
        gt_data: 1D array of ground-truth values.
        pred_data: 1D array of predicted values.

    Returns:
        Dictionary with keys: normalized_mae, raw_mae.
    """
    raw_mae = float(np.mean(np.abs(gt_data - pred_data)))

    gt_std = np.std(gt_data)
    if gt_std < 1e-12:
        return {"normalized_mae": None, "raw_mae": raw_mae}

    gt_mean = np.mean(gt_data)
    gt_norm = (gt_data - gt_mean) / gt_std
    pred_norm = (pred_data - gt_mean) / gt_std

    normalized_mae = float(np.mean(np.abs(gt_norm - pred_norm)))
    return {"normalized_mae": normalized_mae, "raw_mae": raw_mae}


def calc_band_gap_error(gt_data, pred_data):
    """
    Calculate band gap error between ground-truth and predicted band structures.

    The band gap is computed as (min of bands above 0) - (max of bands below 0)
    for each dataset. If either is metallic (no gap), gap is set to 0.

    Args:
        gt_data: Dictionary from load_band_data for ground truth.
        pred_data: Dictionary from load_band_data for prediction.

    Returns:
        Dictionary with keys: gt_band_gap, pred_band_gap, band_gap_error (absolute).
        Returns None for band_gap_error if the system is metallic.
    """
    gt_gap = gt_data["band_gap"]
    gt_is_metal = gt_data["is_metal"]

    if gt_is_metal:
        return {"gt_band_gap": gt_gap, "pred_band_gap": None, "band_gap_error": None}

    # Compute predicted band gap from predicted band data
    pred_bands = pred_data["band_data"]
    below = pred_bands[pred_bands <= 0.0]
    above = pred_bands[pred_bands > 0.0]

    if below.size == 0 or above.size == 0:
        pred_gap = 0.0
    else:
        pred_gap = float(np.min(above) - np.max(below))

    band_gap_error = abs(gt_gap - pred_gap)
    return {
        "gt_band_gap": gt_gap,
        "pred_band_gap": pred_gap,
        "band_gap_error": band_gap_error,
    }


def calc_derivative_correlation(gt_data, pred_data):
    """
    Calculate correlation of band derivatives (numerical gradients) between
    ground-truth and predicted band data.

    The gradient is taken along the k-point axis (axis=0) for each band.
    Pearson correlation is computed over all gradient values within the window.

    Args:
        gt_data: 2D array of shape (n_kpoints, n_selected_bands) for ground truth.
        pred_data: 2D array of shape (n_kpoints, n_selected_bands) for prediction.

    Returns:
        Dictionary with key: derivative_correlation (float or None).
    """
    if gt_data.shape[0] < 2 or pred_data.shape[0] < 2:
        return {"derivative_correlation": None}

    gt_grad = np.gradient(gt_data, axis=0).flatten()
    pred_grad = np.gradient(pred_data, axis=0).flatten()

    if len(gt_grad) < 2 or np.std(gt_grad) < 1e-12 or np.std(pred_grad) < 1e-12:
        return {"derivative_correlation": None}

    corr, _ = pearsonr(gt_grad, pred_grad)
    return {"derivative_correlation": float(corr)}


def process_structure(struct_name, work_dir, energy_margin):
    """
    Process a single structure: load gt/pred band.h5, compute all metrics.

    Args:
        struct_name: Name of the structure subdirectory.
        work_dir: Base working directory.
        energy_margin: Energy margin around VBM/CBM in eV.

    Returns:
        Dictionary of metrics for this structure, or None on failure.
    """
    gt_path = os.path.join(work_dir, struct_name, "gt", "band.h5")
    pred_path = os.path.join(work_dir, struct_name, "pred", "band.h5")

    if not os.path.isfile(gt_path):
        print(f"[WARNING] GT band.h5 not found: {gt_path}")
        return None
    if not os.path.isfile(pred_path):
        print(f"[WARNING] Pred band.h5 not found: {pred_path}")
        return None

    try:
        gt = load_band_data(gt_path)
        pred = load_band_data(pred_path)
    except Exception as e:
        print(f"[ERROR] Failed to load band data for {struct_name}: {e}")
        return None

    # Use GT VBM/CBM as reference
    vbm, cbm = find_vbm_cbm(gt["band_data"], gt["is_metal"])

    # Select bands within the energy window for both gt and pred
    gt_window = select_bands_in_window(gt["band_data"], vbm, cbm, energy_margin)
    pred_window = select_bands_in_window(pred["band_data"], vbm, cbm, energy_margin)

    if gt_window.size == 0 or pred_window.size == 0:
        print(f"[WARNING] No bands in window for {struct_name}")
        return None

    # Ensure same number of points (use minimum)
    n_pts = min(len(gt_window), len(pred_window))
    gt_flat = np.sort(gt_window)[:n_pts]
    pred_flat = np.sort(pred_window)[:n_pts]

    # Linear regression metrics
    lr_metrics = calc_linear_regression_metrics(gt_flat, pred_flat)

    # Normalized MAE
    mae_metrics = calc_normalized_mae(gt_flat, pred_flat)

    # Band gap error
    gap_metrics = calc_band_gap_error(gt, pred)

    # Derivative correlation (needs 2D band data in window)
    # Select full bands (columns) that have any eigenvalue in the window
    e_min = vbm - energy_margin
    e_max = cbm + energy_margin
    gt_bands_2d = gt["band_data"]
    pred_bands_2d = pred["band_data"]

    # Select band indices where the band mean falls within the window
    band_mask = np.any((gt_bands_2d >= e_min) & (gt_bands_2d <= e_max), axis=0)
    gt_selected = gt_bands_2d[:, band_mask]
    pred_selected = pred_bands_2d[:, band_mask] if band_mask.sum() <= pred_bands_2d.shape[1] else pred_bands_2d

    # Ensure shapes match for derivative computation
    n_bands_common = min(gt_selected.shape[1], pred_selected.shape[1])
    if n_bands_common > 0:
        deriv_metrics = calc_derivative_correlation(
            gt_selected[:, :n_bands_common],
            pred_selected[:, :n_bands_common],
        )
    else:
        deriv_metrics = {"derivative_correlation": None}

    result = {
        "structure": struct_name,
        "is_metal": gt["is_metal"],
        "vbm": vbm,
        "cbm": cbm,
        "n_points_in_window": n_pts,
    }
    result.update(lr_metrics)
    result.update(mae_metrics)
    result.update(gap_metrics)
    result.update(deriv_metrics)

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
            "Calculate band structure evaluation metrics (R-squared, slope, "
            "intercept, Pearson r, normalized MAE, band gap error, derivative "
            "correlation) by comparing gt/ and pred/ band.h5 files."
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
        help="Energy margin around VBM/CBM in eV for band selection window (default: 3.0).",
    )
    args = parser.parse_args()

    structures = get_all_structures(args.work_dir)
    print(f"Found {len(structures)} structures in {args.work_dir}")

    if not structures:
        print("[ERROR] No valid structures found. Exiting.")
        return

    all_results = []
    for struct_name in structures:
        result = process_structure(struct_name, args.work_dir, args.energy_margin)
        if result is not None:
            all_results.append(result)

    print(f"\nSuccessfully processed {len(all_results)}/{len(structures)} structures.\n")

    if not all_results:
        print("[ERROR] No results to summarize.")
        return

    # Separate metals and non-metals
    metal_results = [r for r in all_results if r["is_metal"]]
    nonmetal_results = [r for r in all_results if not r["is_metal"]]

    # Collect metric arrays
    def collect_metric(results, key):
        return [r[key] for r in results if r.get(key) is not None]

    # ---- Overall statistics ----
    print("=" * 80)
    print("OVERALL STATISTICS (all structures)")
    print("=" * 80)

    r2_vals = collect_metric(all_results, "r_squared")
    slope_vals = collect_metric(all_results, "slope")
    intercept_vals = collect_metric(all_results, "intercept")
    pearson_vals = collect_metric(all_results, "pearson_r")
    nmae_vals = collect_metric(all_results, "normalized_mae")
    raw_mae_vals = collect_metric(all_results, "raw_mae")
    deriv_vals = collect_metric(all_results, "derivative_correlation")

    if r2_vals:
        print(f"  R-squared:              mean={np.mean(r2_vals):.6f}  std={np.std(r2_vals):.6f}  "
              f"median={np.median(r2_vals):.6f}  min={np.min(r2_vals):.6f}  max={np.max(r2_vals):.6f}")
    if slope_vals:
        print(f"  Slope:                  mean={np.mean(slope_vals):.6f}  std={np.std(slope_vals):.6f}  "
              f"median={np.median(slope_vals):.6f}  min={np.min(slope_vals):.6f}  max={np.max(slope_vals):.6f}")
    if intercept_vals:
        print(f"  Intercept:              mean={np.mean(intercept_vals):.6f}  std={np.std(intercept_vals):.6f}  "
              f"median={np.median(intercept_vals):.6f}  min={np.min(intercept_vals):.6f}  max={np.max(intercept_vals):.6f}")
    if pearson_vals:
        print(f"  Pearson r:              mean={np.mean(pearson_vals):.6f}  std={np.std(pearson_vals):.6f}  "
              f"median={np.median(pearson_vals):.6f}  min={np.min(pearson_vals):.6f}  max={np.max(pearson_vals):.6f}")
    if nmae_vals:
        print(f"  Normalized MAE:         mean={np.mean(nmae_vals):.6f}  std={np.std(nmae_vals):.6f}  "
              f"median={np.median(nmae_vals):.6f}  min={np.min(nmae_vals):.6f}  max={np.max(nmae_vals):.6f}")
    if raw_mae_vals:
        print(f"  Raw MAE (eV):           mean={np.mean(raw_mae_vals):.6f}  std={np.std(raw_mae_vals):.6f}  "
              f"median={np.median(raw_mae_vals):.6f}  min={np.min(raw_mae_vals):.6f}  max={np.max(raw_mae_vals):.6f}")
    if deriv_vals:
        print(f"  Derivative Correlation: mean={np.mean(deriv_vals):.6f}  std={np.std(deriv_vals):.6f}  "
              f"median={np.median(deriv_vals):.6f}  min={np.min(deriv_vals):.6f}  max={np.max(deriv_vals):.6f}")

    # ---- Non-metal band gap error ----
    gap_error_vals = collect_metric(nonmetal_results, "band_gap_error")
    if gap_error_vals:
        print(f"\n  Band Gap Error (non-metals only, eV):")
        print(f"    mean={np.mean(gap_error_vals):.6f}  std={np.std(gap_error_vals):.6f}  "
              f"median={np.median(gap_error_vals):.6f}  min={np.min(gap_error_vals):.6f}  max={np.max(gap_error_vals):.6f}")

    # ---- Metal statistics ----
    if metal_results:
        print(f"\n{'=' * 80}")
        print(f"METAL STATISTICS ({len(metal_results)} structures)")
        print(f"{'=' * 80}")
        m_r2 = collect_metric(metal_results, "r_squared")
        m_mae = collect_metric(metal_results, "raw_mae")
        m_deriv = collect_metric(metal_results, "derivative_correlation")
        if m_r2:
            print(f"  R-squared:              mean={np.mean(m_r2):.6f}  std={np.std(m_r2):.6f}")
        if m_mae:
            print(f"  Raw MAE (eV):           mean={np.mean(m_mae):.6f}  std={np.std(m_mae):.6f}")
        if m_deriv:
            print(f"  Derivative Correlation: mean={np.mean(m_deriv):.6f}  std={np.std(m_deriv):.6f}")

    # ---- Non-metal statistics ----
    if nonmetal_results:
        print(f"\n{'=' * 80}")
        print(f"NON-METAL STATISTICS ({len(nonmetal_results)} structures)")
        print(f"{'=' * 80}")
        nm_r2 = collect_metric(nonmetal_results, "r_squared")
        nm_mae = collect_metric(nonmetal_results, "raw_mae")
        nm_deriv = collect_metric(nonmetal_results, "derivative_correlation")
        if nm_r2:
            print(f"  R-squared:              mean={np.mean(nm_r2):.6f}  std={np.std(nm_r2):.6f}")
        if nm_mae:
            print(f"  Raw MAE (eV):           mean={np.mean(nm_mae):.6f}  std={np.std(nm_mae):.6f}")
        if nm_deriv:
            print(f"  Derivative Correlation: mean={np.mean(nm_deriv):.6f}  std={np.std(nm_deriv):.6f}")

    # ---- Save summary JSON ----
    summary = {
        "energy_margin_eV": args.energy_margin,
        "total_structures": len(structures),
        "successful_structures": len(all_results),
        "n_metals": len(metal_results),
        "n_nonmetals": len(nonmetal_results),
        "overall": {
            "r_squared_mean": float(np.mean(r2_vals)) if r2_vals else None,
            "r_squared_std": float(np.std(r2_vals)) if r2_vals else None,
            "slope_mean": float(np.mean(slope_vals)) if slope_vals else None,
            "intercept_mean": float(np.mean(intercept_vals)) if intercept_vals else None,
            "pearson_r_mean": float(np.mean(pearson_vals)) if pearson_vals else None,
            "normalized_mae_mean": float(np.mean(nmae_vals)) if nmae_vals else None,
            "raw_mae_mean": float(np.mean(raw_mae_vals)) if raw_mae_vals else None,
            "derivative_correlation_mean": float(np.mean(deriv_vals)) if deriv_vals else None,
            "band_gap_error_mean": float(np.mean(gap_error_vals)) if gap_error_vals else None,
        },
        "per_structure": all_results,
    }

    summary = sanitize_for_json(summary)
    output_json = os.path.join(args.work_dir, "band_metrics_summary.json")
    with open(output_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {output_json}")


if __name__ == "__main__":
    main()
