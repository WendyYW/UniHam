"""
step3_calc_dos.py - Calculate and compare DOS for ground-truth and predicted Hamiltonians.

Uses the DeepH dock tool to compute the density of states (DOS) for both GT and
predicted Hamiltonian data, then compares them using multiple error metrics including
MAE, RMSE, max error, relative errors, correlation, and peak energy error.

Expected directory structure:
    <work_dir>/
        <structure_name>/
            gt/           # Ground-truth Hamiltonian data
            pred/         # Predicted Hamiltonian data

Usage:
    # Calculate and compare DOS for all structures:
    python step3_calc_dos.py --work-dir /path/to/work_dir

    # Calculate for specific structures with custom parameters:
    python step3_calc_dos.py --work-dir /path/to/work_dir \
        --structures struct1 struct2 \
        --kp-density 0.05 \
        --method gaussian \
        --energy-window -8.0 8.0 \
        --energy-num 2001

    # Merge results from multiple runs:
    python step3_calc_dos.py --work-dir /path/to/work_dir --merge-results
"""

import argparse
import json
import os
import subprocess
import sys
import time
import traceback

import h5py
import numpy as np


def run_calc_dos(data_path, kp_density=0.1, parallel_num=64,
                 dos_method="tetrahedron", energy_window=(-10.0, 10.0),
                 energy_num=1001, smearing=0.1):
    """
    Run DOS calculation using DeepH dock tool.

    Executes 'dock compute eigen calc-dos' with the specified parameters.

    Args:
        data_path: Path to the Hamiltonian data directory (gt or pred).
        kp_density: K-point density for Brillouin zone sampling.
        parallel_num: Number of parallel cores to use.
        dos_method: DOS calculation method ('gaussian' or 'tetrahedron').
        energy_window: Tuple of (min, max) energy relative to Fermi level in eV.
        energy_num: Number of energy points in the DOS.
        smearing: Gaussian smearing width in eV (used when method is 'gaussian').

    Returns:
        True if the calculation succeeded, False otherwise.
    """
    cmd = [
        "dock", "compute", "eigen", "calc-dos",
        "--input_dir", data_path,
        "--kp_density", str(kp_density),
        "--parallel_num", str(parallel_num),
        "--dos_method", dos_method,
        "--energy_window", str(energy_window[0]), str(energy_window[1]),
        "--energy_num", str(energy_num),
        "--smearing", str(smearing),
    ]

    print(f"[INFO] Running DOS calculation: {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd,
            cwd=data_path,
            capture_output=True,
            text=True,
            timeout=3600,
        )
        if result.returncode != 0:
            print(f"[ERROR] DOS calculation failed for {data_path}")
            print(f"  stdout: {result.stdout[-500:]}" if result.stdout else "")
            print(f"  stderr: {result.stderr[-500:]}" if result.stderr else "")
            return False
        print(f"[INFO] DOS calculation completed for {data_path}")
        return True
    except subprocess.TimeoutExpired:
        print(f"[ERROR] DOS calculation timed out for {data_path}")
        return False
    except FileNotFoundError:
        print("[ERROR] 'dock' command not found. Make sure DeepH is installed and in PATH.")
        return False
    except Exception as e:
        print(f"[ERROR] DOS calculation failed for {data_path}: {e}")
        return False


def load_dos_data(data_path):
    """
    Load DOS data from an HDF5 file.

    Handles multiple key naming conventions that may appear in different
    versions of the dock tool output:
      - energy/dos_data
      - energy/dos
      - energies/dos

    Args:
        data_path: Path to the directory containing dos.h5.

    Returns:
        Tuple of (energies, dos) as numpy arrays, or (None, None) on failure.
    """
    dos_file = os.path.join(data_path, "dos.h5")
    if not os.path.exists(dos_file):
        print(f"[ERROR] DOS file not found: {dos_file}")
        return None, None

    try:
        with h5py.File(dos_file, "r") as f:
            # Try different key naming conventions
            energy_keys = ["energy", "energies"]
            dos_keys = ["dos_data", "dos"]

            energies = None
            dos = None

            for ek in energy_keys:
                if ek in f:
                    energies = np.array(f[ek])
                    break

            for dk in dos_keys:
                if dk in f:
                    dos = np.array(f[dk])
                    break

            if energies is None or dos is None:
                # Print available keys for debugging
                available_keys = list(f.keys())
                print(f"[ERROR] Could not find expected keys in {dos_file}")
                print(f"  Available keys: {available_keys}")
                return None, None

            print(f"[INFO] Loaded DOS data from {dos_file}: "
                  f"energies shape={energies.shape}, dos shape={dos.shape}")
            return energies, dos

    except Exception as e:
        print(f"[ERROR] Failed to load DOS file {dos_file}: {e}")
        return None, None


def compare_dos(gt_path, pred_path):
    """
    Compare ground-truth and predicted DOS data.

    Computes multiple error metrics:
      - MAE (Mean Absolute Error)
      - RMSE (Root Mean Squared Error)
      - Max absolute error
      - Relative MAE and RMSE (normalized by GT range)
      - Pearson correlation coefficient
      - Peak energy error (difference in energy at maximum DOS)

    Args:
        gt_path: Path to the ground-truth data directory.
        pred_path: Path to the predicted data directory.

    Returns:
        Dictionary of comparison metrics, or None on failure.
    """
    gt_energies, gt_dos = load_dos_data(gt_path)
    pred_energies, pred_dos = load_dos_data(pred_path)

    if gt_energies is None or pred_energies is None:
        return None

    # Ensure DOS arrays are 1D (total DOS). If multi-dimensional, sum over orbitals.
    if gt_dos.ndim > 1:
        gt_dos_total = np.sum(gt_dos, axis=0) if gt_dos.shape[0] < gt_dos.shape[-1] else np.sum(gt_dos, axis=-1)
    else:
        gt_dos_total = gt_dos

    if pred_dos.ndim > 1:
        pred_dos_total = np.sum(pred_dos, axis=0) if pred_dos.shape[0] < pred_dos.shape[-1] else np.sum(pred_dos, axis=-1)
    else:
        pred_dos_total = pred_dos

    # Interpolate if energy grids differ
    if len(gt_energies) != len(pred_energies) or not np.allclose(gt_energies, pred_energies, atol=1e-6):
        print("[INFO] Energy grids differ, interpolating predicted DOS onto GT grid.")
        pred_dos_total = np.interp(gt_energies, pred_energies, pred_dos_total)

    energies = gt_energies

    # Compute error metrics
    diff = pred_dos_total - gt_dos_total
    abs_diff = np.abs(diff)

    mae = float(np.mean(abs_diff))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    max_error = float(np.max(abs_diff))

    # Relative errors (normalized by range of GT DOS)
    gt_range = float(np.max(gt_dos_total) - np.min(gt_dos_total))
    if gt_range > 1e-10:
        relative_mae = mae / gt_range
        relative_rmse = rmse / gt_range
    else:
        relative_mae = float("nan")
        relative_rmse = float("nan")

    # Pearson correlation
    if np.std(gt_dos_total) > 1e-10 and np.std(pred_dos_total) > 1e-10:
        correlation = float(np.corrcoef(gt_dos_total, pred_dos_total)[0, 1])
    else:
        correlation = float("nan")

    # Peak energy error
    gt_peak_idx = int(np.argmax(gt_dos_total))
    pred_peak_idx = int(np.argmax(pred_dos_total))
    gt_peak_energy = float(energies[gt_peak_idx])
    pred_peak_energy = float(energies[pred_peak_idx])
    peak_energy_error = float(abs(pred_peak_energy - gt_peak_energy))

    results = {
        "mae": mae,
        "rmse": rmse,
        "max_error": max_error,
        "relative_mae": relative_mae,
        "relative_rmse": relative_rmse,
        "correlation": correlation,
        "gt_peak_energy": gt_peak_energy,
        "pred_peak_energy": pred_peak_energy,
        "peak_energy_error_eV": peak_energy_error,
        "num_energy_points": len(energies),
        "energy_range": [float(energies[0]), float(energies[-1])],
    }

    print(f"[INFO] DOS comparison results:")
    print(f"  MAE:              {mae:.6f}")
    print(f"  RMSE:             {rmse:.6f}")
    print(f"  Max Error:        {max_error:.6f}")
    print(f"  Relative MAE:     {relative_mae:.6f}")
    print(f"  Relative RMSE:    {relative_rmse:.6f}")
    print(f"  Correlation:      {correlation:.6f}")
    print(f"  Peak Energy Error: {peak_energy_error:.4f} eV")

    return results


def process_structure(struct_name, work_dir, parallel_num=64, kp_density=0.1,
                      dos_method="tetrahedron", energy_window=(-10.0, 10.0),
                      energy_num=1001, smearing=0.1):
    """
    Process a single structure: compute DOS for GT and pred, then compare.

    Args:
        struct_name: Name of the structure subdirectory.
        work_dir: Base working directory containing structure subdirectories.
        parallel_num: Number of parallel cores for dock calculation.
        kp_density: K-point density for BZ sampling.
        dos_method: DOS method ('gaussian' or 'tetrahedron').
        energy_window: Tuple of (min, max) energy relative to Fermi level.
        energy_num: Number of energy points.
        smearing: Gaussian smearing width in eV.

    Returns:
        Dictionary with results and status, or None on failure.
    """
    struct_dir = os.path.join(work_dir, struct_name)
    gt_path = os.path.join(struct_dir, "gt")
    pred_path = os.path.join(struct_dir, "pred")

    if not os.path.isdir(gt_path):
        print(f"[WARNING] GT directory not found: {gt_path}")
        return None
    if not os.path.isdir(pred_path):
        print(f"[WARNING] Pred directory not found: {pred_path}")
        return None

    print(f"\n{'='*60}")
    print(f"Processing structure: {struct_name}")
    print(f"{'='*60}")

    result = {
        "structure": struct_name,
        "gt_dos_computed": False,
        "pred_dos_computed": False,
        "comparison": None,
    }

    # Compute GT DOS
    gt_dos_file = os.path.join(gt_path, "dos.h5")
    if os.path.exists(gt_dos_file):
        print(f"[INFO] GT DOS file already exists, skipping calculation.")
        result["gt_dos_computed"] = True
    else:
        print(f"[INFO] Computing GT DOS...")
        success = run_calc_dos(
            gt_path, kp_density=kp_density, parallel_num=parallel_num,
            dos_method=dos_method, energy_window=energy_window,
            energy_num=energy_num, smearing=smearing,
        )
        result["gt_dos_computed"] = success

    # Compute Pred DOS
    pred_dos_file = os.path.join(pred_path, "dos.h5")
    if os.path.exists(pred_dos_file):
        print(f"[INFO] Pred DOS file already exists, skipping calculation.")
        result["pred_dos_computed"] = True
    else:
        print(f"[INFO] Computing Pred DOS...")
        success = run_calc_dos(
            pred_path, kp_density=kp_density, parallel_num=parallel_num,
            dos_method=dos_method, energy_window=energy_window,
            energy_num=energy_num, smearing=smearing,
        )
        result["pred_dos_computed"] = success

    # Compare if both are available
    if os.path.exists(gt_dos_file) and os.path.exists(pred_dos_file):
        print(f"[INFO] Comparing GT and Pred DOS...")
        comparison = compare_dos(gt_path, pred_path)
        result["comparison"] = comparison
    else:
        print(f"[WARNING] Cannot compare: missing DOS files.")

    # Save per-structure result
    result_file = os.path.join(struct_dir, "dos_comparison_result.json")
    try:
        with open(result_file, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[INFO] Results saved to {result_file}")
    except Exception as e:
        print(f"[WARNING] Failed to save result file: {e}")

    return result


def merge_results(work_dir):
    """
    Merge per-structure DOS comparison results into a single summary file.

    Scans all structure subdirectories for dos_comparison_result.json files
    and aggregates them into a summary with overall statistics.

    Args:
        work_dir: Base working directory containing structure subdirectories.
    """
    all_results = []
    struct_dirs = sorted([
        d for d in os.listdir(work_dir)
        if os.path.isdir(os.path.join(work_dir, d))
    ])

    for struct_name in struct_dirs:
        result_file = os.path.join(work_dir, struct_name, "dos_comparison_result.json")
        if os.path.exists(result_file):
            try:
                with open(result_file, "r") as f:
                    result = json.load(f)
                all_results.append(result)
            except Exception as e:
                print(f"[WARNING] Failed to load {result_file}: {e}")

    if not all_results:
        print("[WARNING] No result files found to merge.")
        return

    # Compute summary statistics
    mae_values = []
    rmse_values = []
    corr_values = []
    peak_errors = []

    for r in all_results:
        comp = r.get("comparison")
        if comp is not None:
            if not np.isnan(comp.get("mae", float("nan"))):
                mae_values.append(comp["mae"])
            if not np.isnan(comp.get("rmse", float("nan"))):
                rmse_values.append(comp["rmse"])
            if not np.isnan(comp.get("correlation", float("nan"))):
                corr_values.append(comp["correlation"])
            if not np.isnan(comp.get("peak_energy_error_eV", float("nan"))):
                peak_errors.append(comp["peak_energy_error_eV"])

    summary = {
        "total_structures": len(struct_dirs),
        "results_found": len(all_results),
        "successful_comparisons": len(mae_values),
        "statistics": {},
        "per_structure": all_results,
    }

    if mae_values:
        summary["statistics"] = {
            "mae": {
                "mean": float(np.mean(mae_values)),
                "std": float(np.std(mae_values)),
                "min": float(np.min(mae_values)),
                "max": float(np.max(mae_values)),
                "median": float(np.median(mae_values)),
            },
            "rmse": {
                "mean": float(np.mean(rmse_values)),
                "std": float(np.std(rmse_values)),
                "min": float(np.min(rmse_values)),
                "max": float(np.max(rmse_values)),
                "median": float(np.median(rmse_values)),
            },
            "correlation": {
                "mean": float(np.mean(corr_values)),
                "std": float(np.std(corr_values)),
                "min": float(np.min(corr_values)),
                "max": float(np.max(corr_values)),
                "median": float(np.median(corr_values)),
            },
            "peak_energy_error_eV": {
                "mean": float(np.mean(peak_errors)),
                "std": float(np.std(peak_errors)),
                "min": float(np.min(peak_errors)),
                "max": float(np.max(peak_errors)),
                "median": float(np.median(peak_errors)),
            },
        }

    output_file = os.path.join(work_dir, "dos_comparison_summary.json")
    with open(output_file, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"DOS Comparison Summary")
    print(f"{'='*60}")
    print(f"Total structures:       {summary['total_structures']}")
    print(f"Results found:          {summary['results_found']}")
    print(f"Successful comparisons: {summary['successful_comparisons']}")
    if mae_values:
        stats = summary["statistics"]
        print(f"MAE  - mean: {stats['mae']['mean']:.6f}, "
              f"std: {stats['mae']['std']:.6f}, "
              f"median: {stats['mae']['median']:.6f}")
        print(f"RMSE - mean: {stats['rmse']['mean']:.6f}, "
              f"std: {stats['rmse']['std']:.6f}, "
              f"median: {stats['rmse']['median']:.6f}")
        print(f"Corr - mean: {stats['correlation']['mean']:.6f}, "
              f"std: {stats['correlation']['std']:.6f}, "
              f"median: {stats['correlation']['median']:.6f}")
        print(f"Peak Error (eV) - mean: {stats['peak_energy_error_eV']['mean']:.4f}, "
              f"std: {stats['peak_energy_error_eV']['std']:.4f}")
    print(f"\nSummary saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Calculate and compare DOS for GT and predicted Hamiltonians "
                    "using DeepH dock tool.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python step3_calc_dos.py --work-dir /path/to/work_dir\n"
            "  python step3_calc_dos.py --work-dir /path/to/work_dir "
            "--method gaussian --smearing 0.05\n"
            "  python step3_calc_dos.py --work-dir /path/to/work_dir --merge-results\n"
        ),
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        required=True,
        help="Working directory containing structure subdirectories, each with gt/ and pred/ folders.",
    )
    parser.add_argument(
        "--kp-density",
        type=float,
        default=0.1,
        help="K-point density for Brillouin zone sampling (default: 0.1).",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=64,
        help="Number of parallel cores per DOS calculation (default: 64).",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="tetrahedron",
        choices=["gaussian", "tetrahedron"],
        help="DOS calculation method: 'gaussian' or 'tetrahedron' (default: tetrahedron).",
    )
    parser.add_argument(
        "--energy-window",
        type=float,
        nargs=2,
        default=[-10.0, 10.0],
        metavar=("E_MIN", "E_MAX"),
        help="Energy window relative to Fermi level in eV (default: -10.0 10.0).",
    )
    parser.add_argument(
        "--energy-num",
        type=int,
        default=1001,
        help="Number of energy points for DOS (default: 1001).",
    )
    parser.add_argument(
        "--smearing",
        type=float,
        default=0.1,
        help="Gaussian smearing width in eV, used when method is 'gaussian' (default: 0.1).",
    )
    parser.add_argument(
        "--structures",
        type=str,
        nargs="+",
        default=None,
        help="Specific structure names to process. If not given, all subdirectories are processed.",
    )
    parser.add_argument(
        "--merge-results",
        action="store_true",
        help="Merge per-structure result JSON files into a summary instead of computing.",
    )

    args = parser.parse_args()

    work_dir = os.path.abspath(args.work_dir)
    if not os.path.isdir(work_dir):
        print(f"[ERROR] Working directory not found: {work_dir}")
        sys.exit(1)

    # Merge mode
    if args.merge_results:
        merge_results(work_dir)
        return

    # Determine structures to process
    if args.structures:
        structures = args.structures
    else:
        structures = sorted([
            d for d in os.listdir(work_dir)
            if os.path.isdir(os.path.join(work_dir, d))
        ])

    if not structures:
        print("[WARNING] No structure directories found.")
        sys.exit(0)

    print(f"[INFO] Work directory: {work_dir}")
    print(f"[INFO] Structures to process: {len(structures)}")
    print(f"[INFO] K-point density: {args.kp_density}")
    print(f"[INFO] DOS method: {args.method}")
    print(f"[INFO] Energy window: {args.energy_window}")
    print(f"[INFO] Energy points: {args.energy_num}")
    print(f"[INFO] Smearing: {args.smearing} eV")
    print(f"[INFO] Parallel cores: {args.parallel}")

    energy_window = tuple(args.energy_window)

    # Process structures sequentially
    all_results = []
    success_count = 0
    fail_count = 0

    for i, struct_name in enumerate(structures):
        print(f"\n[{i+1}/{len(structures)}] Processing: {struct_name}")
        t0 = time.time()
        try:
            result = process_structure(
                struct_name=struct_name,
                work_dir=work_dir,
                parallel_num=args.parallel,
                kp_density=args.kp_density,
                dos_method=args.method,
                energy_window=energy_window,
                energy_num=args.energy_num,
                smearing=args.smearing,
            )
            if result is not None and result.get("comparison") is not None:
                success_count += 1
            else:
                fail_count += 1
            all_results.append(result)
        except Exception as e:
            print(f"[ERROR] Exception processing {struct_name}: {e}")
            traceback.print_exc()
            fail_count += 1
        elapsed = time.time() - t0
        print(f"[INFO] Time for {struct_name}: {elapsed:.1f}s")

    print(f"\n{'='*60}")
    print(f"Processing Complete")
    print(f"{'='*60}")
    print(f"Total: {len(structures)}, Success: {success_count}, Failed: {fail_count}")

    # Auto-merge results at the end
    merge_results(work_dir)


if __name__ == "__main__":
    main()
