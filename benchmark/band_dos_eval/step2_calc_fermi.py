"""
step2_calc_fermi.py - Calculate Fermi energy for GT and predicted Hamiltonians.

Uses the DeepH dock tool ("dock compute eigen find-fermi") to compute Fermi
energies for both ground-truth and predicted Hamiltonians in each structure's
work directory. Updates each info.json with the computed Fermi energy.

Usage:
    python step2_calc_fermi.py \
        --work-dir /path/to/workdir \
        --kp-density 0.1 \
        --parallel 32

    # Process only specific structures:
    python step2_calc_fermi.py \
        --work-dir /path/to/workdir \
        --structures struct_001 struct_002

    # Merge all per-structure result JSONs into one file:
    python step2_calc_fermi.py \
        --work-dir /path/to/workdir \
        --merge-results
"""

import argparse
import json
import os
import subprocess
import sys


def run_find_fermi(data_path, kp_density, parallel_num):
    """
    Run the DeepH dock find-fermi command for a given data directory.

    Executes: dock compute eigen find-fermi <data_path> --kp-density <val>
              --parallel-num <val>

    Args:
        data_path: Path to directory containing POSCAR, overlap.h5,
                   hamiltonian.h5, and info.json.
        kp_density: K-point density in inverse Angstroms.
        parallel_num: Number of parallel cores for the computation.

    Returns:
        Fermi energy in eV (float) on success, or None on failure.
    """
    cmd = [
        "dock", "compute", "eigen", "find-fermi",
        str(data_path),
        "--kp-density", str(kp_density),
        "--parallel-num", str(parallel_num),
    ]

    print(f"  Running: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=3600,
        )
    except subprocess.TimeoutExpired:
        print(f"  [ERROR] Command timed out for {data_path}")
        return None
    except Exception as e:
        print(f"  [ERROR] Failed to run command for {data_path}: {e}")
        return None

    if result.returncode != 0:
        print(f"  [ERROR] Command failed (returncode={result.returncode})")
        print(f"  stderr: {result.stderr.strip()}")
        return None

    # Parse Fermi energy from stdout
    # Expected output line: "Fermi energy: <value> eV" or similar
    stdout = result.stdout.strip()
    fermi_energy = None

    for line in stdout.split("\n"):
        line_lower = line.strip().lower()
        if "fermi" in line_lower and "ev" in line_lower:
            # Try to extract the numeric value
            parts = line.strip().split()
            for i, part in enumerate(parts):
                try:
                    val = float(part)
                    fermi_energy = val
                except ValueError:
                    continue

    if fermi_energy is None:
        # Fallback: try to read from the info.json that dock may have updated
        info_path = os.path.join(data_path, "info.json")
        if os.path.exists(info_path):
            with open(info_path, "r") as f:
                info_data = json.load(f)
            if "fermi_energy" in info_data:
                fermi_energy = info_data["fermi_energy"]
            elif "fermi_energy_eV" in info_data:
                fermi_energy = info_data["fermi_energy_eV"]

    if fermi_energy is not None:
        print(f"  Fermi energy: {fermi_energy} eV")
    else:
        print(f"  [WARNING] Could not parse Fermi energy from output")
        print(f"  stdout: {stdout}")

    return fermi_energy


def update_info_json(data_path, fermi_energy_eV):
    """
    Update info.json in the given directory with the computed Fermi energy.

    Args:
        data_path: Path to directory containing info.json.
        fermi_energy_eV: Fermi energy value in eV to write.
    """
    info_path = os.path.join(data_path, "info.json")

    if os.path.exists(info_path):
        with open(info_path, "r") as f:
            info_data = json.load(f)
    else:
        info_data = {}

    info_data["fermi_energy_eV"] = fermi_energy_eV

    with open(info_path, "w") as f:
        json.dump(info_data, f, indent=2)


def process_structure(struct_name, work_dir, kp_density, parallel_num):
    """
    Process a single structure: compute Fermi energy for both GT and predicted.

    Args:
        struct_name: Name of the structure subdirectory.
        work_dir: Base working directory.
        kp_density: K-point density in inverse Angstroms.
        parallel_num: Number of parallel cores.

    Returns:
        Dict with structure name and Fermi energies for gt and pred.
    """
    struct_dir = os.path.join(work_dir, struct_name)
    gt_dir = os.path.join(struct_dir, "gt")
    pred_dir = os.path.join(struct_dir, "pred")

    result = {
        "structure": struct_name,
        "gt_fermi_eV": None,
        "pred_fermi_eV": None,
        "status": "pending",
    }

    # Process ground truth
    if os.path.isdir(gt_dir):
        print(f"[{struct_name}] Computing GT Fermi energy...")
        gt_fermi = run_find_fermi(gt_dir, kp_density, parallel_num)
        if gt_fermi is not None:
            update_info_json(gt_dir, gt_fermi)
            result["gt_fermi_eV"] = gt_fermi
        else:
            print(f"[{struct_name}] GT Fermi energy computation failed.")
    else:
        print(f"[{struct_name}] GT directory not found: {gt_dir}")

    # Process prediction
    if os.path.isdir(pred_dir):
        print(f"[{struct_name}] Computing predicted Fermi energy...")
        pred_fermi = run_find_fermi(pred_dir, kp_density, parallel_num)
        if pred_fermi is not None:
            update_info_json(pred_dir, pred_fermi)
            result["pred_fermi_eV"] = pred_fermi
        else:
            print(f"[{struct_name}] Predicted Fermi energy computation failed.")
    else:
        print(f"[{struct_name}] Pred directory not found: {pred_dir}")

    # Determine status
    if result["gt_fermi_eV"] is not None and result["pred_fermi_eV"] is not None:
        result["status"] = "success"
    elif result["gt_fermi_eV"] is not None or result["pred_fermi_eV"] is not None:
        result["status"] = "partial"
    else:
        result["status"] = "failed"

    # Save per-structure result
    result_path = os.path.join(struct_dir, "fermi_result.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)

    return result


def merge_results(work_dir):
    """
    Merge all per-structure fermi_result.json files into a single summary.

    Args:
        work_dir: Base working directory.
    """
    all_results = []
    for struct_name in sorted(os.listdir(work_dir)):
        result_path = os.path.join(work_dir, struct_name, "fermi_result.json")
        if os.path.isfile(result_path):
            with open(result_path, "r") as f:
                all_results.append(json.load(f))

    merged_path = os.path.join(work_dir, "fermi_results_merged.json")
    with open(merged_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Print summary
    total = len(all_results)
    success = sum(1 for r in all_results if r.get("status") == "success")
    partial = sum(1 for r in all_results if r.get("status") == "partial")
    failed = sum(1 for r in all_results if r.get("status") == "failed")

    print(f"\nMerged {total} results to {merged_path}")
    print(f"  Success: {success}, Partial: {partial}, Failed: {failed}")

    return merged_path


def main():
    parser = argparse.ArgumentParser(
        description="Calculate Fermi energy for GT and predicted Hamiltonians "
                    "using the DeepH dock tool."
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        required=True,
        help="Working directory containing structure subdirectories "
             "(each with gt/ and pred/ subdirs).",
    )
    parser.add_argument(
        "--kp-density",
        type=float,
        default=0.1,
        help="K-point density in inverse Angstroms (default: 0.1).",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=32,
        help="Number of cores per calculation (default: 32).",
    )
    parser.add_argument(
        "--structures",
        type=str,
        nargs="+",
        default=None,
        help="Specific structure names to process. If not given, process all "
             "subdirectories in work-dir.",
    )
    parser.add_argument(
        "--merge-results",
        action="store_true",
        help="Merge all per-structure fermi_result.json files into a single "
             "summary file.",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.work_dir):
        raise FileNotFoundError(f"Work directory not found: {args.work_dir}")

    # If only merging, do that and exit
    if args.merge_results:
        merge_results(args.work_dir)
        return

    # Determine which structures to process
    if args.structures:
        struct_names = args.structures
    else:
        struct_names = sorted([
            d for d in os.listdir(args.work_dir)
            if os.path.isdir(os.path.join(args.work_dir, d))
        ])

    print(f"Processing {len(struct_names)} structures...")
    print(f"  Work dir:    {args.work_dir}")
    print(f"  KP density:  {args.kp_density}")
    print(f"  Parallel:    {args.parallel}")
    print()

    # Sequential processing (Fermi computation is already parallelized internally)
    all_results = []
    for i, struct_name in enumerate(struct_names):
        print(f"=== [{i + 1}/{len(struct_names)}] {struct_name} ===")
        result = process_structure(
            struct_name, args.work_dir, args.kp_density, args.parallel
        )
        all_results.append(result)
        print(f"  Status: {result['status']}")
        print()

    # Print final summary
    success = sum(1 for r in all_results if r["status"] == "success")
    partial = sum(1 for r in all_results if r["status"] == "partial")
    failed = sum(1 for r in all_results if r["status"] == "failed")

    print("=" * 60)
    print(f"Completed: {success} success, {partial} partial, {failed} failed "
          f"(total: {len(all_results)})")

    # Save overall results
    summary_path = os.path.join(args.work_dir, "fermi_results_merged.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Results saved to {summary_path}")


if __name__ == "__main__":
    main()
