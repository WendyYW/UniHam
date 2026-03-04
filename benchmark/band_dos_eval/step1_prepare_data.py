"""
step1_prepare_data.py - Prepare evaluation data for band/DOS calculation.

Organizes ground-truth (GT) and predicted Hamiltonian files into a structured
work directory. For each structure, creates gt/ and pred/ subdirectories with
the necessary symlinks and a patched info.json containing the occupation number.

Usage:
    python step1_prepare_data.py \
        --occupation-file occupation_list.txt \
        --gt-dir /path/to/ground_truth_deeph \
        --pred-dir /path/to/predicted_h5 \
        --work-dir /path/to/output_workdir \
        --workers 64
"""

import argparse
import json
import os
import shutil
from multiprocessing import Pool


def load_occupation_file(occupation_file):
    """
    Load occupation numbers from a tab-separated file.

    Args:
        occupation_file: Path to file with lines of "folder_name\\toccupation".

    Returns:
        Dict mapping folder_name -> occupation_number (float).
    """
    occupation_map = {}
    with open(occupation_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                folder_name = parts[0].strip()
                occupation = float(parts[1].strip())
                occupation_map[folder_name] = occupation
    print(f"Loaded {len(occupation_map)} occupation entries from {occupation_file}")
    return occupation_map


def process_single_structure(task):
    """
    Prepare gt/ and pred/ directories for a single structure.

    Creates the directory structure, copies info.json with injected occupation
    field, and creates symlinks for POSCAR, overlap.h5, and hamiltonian.h5.

    Args:
        task: Dict with keys:
            - struct_name: Name of the structure.
            - occupation: Occupation number (float).
            - gt_dir: Base ground-truth directory.
            - pred_dir: Base prediction directory.
            - work_dir: Base output working directory.

    Returns:
        Tuple of (struct_name, success_bool, message).
    """
    struct_name = task["struct_name"]
    occupation = task["occupation"]
    gt_dir = task["gt_dir"]
    pred_dir = task["pred_dir"]
    work_dir = task["work_dir"]

    gt_source = os.path.join(gt_dir, struct_name)
    pred_source = os.path.join(pred_dir, struct_name)

    struct_work_dir = os.path.join(work_dir, struct_name)
    gt_work = os.path.join(struct_work_dir, "gt")
    pred_work = os.path.join(struct_work_dir, "pred")

    try:
        # Check that source directories exist
        if not os.path.isdir(gt_source):
            return (struct_name, False, f"GT source not found: {gt_source}")

        # Create work directories
        os.makedirs(gt_work, exist_ok=True)
        os.makedirs(pred_work, exist_ok=True)

        # --- Process info.json ---
        info_json_path = os.path.join(gt_source, "info.json")
        if os.path.exists(info_json_path):
            with open(info_json_path, "r") as f:
                info_data = json.load(f)
        else:
            info_data = {}

        # Inject occupation number
        info_data["occupation"] = occupation

        # Write info.json to both gt and pred
        for target_dir in [gt_work, pred_work]:
            target_info = os.path.join(target_dir, "info.json")
            with open(target_info, "w") as f:
                json.dump(info_data, f, indent=2)

        # --- Create symlinks for GT ---
        # POSCAR
        poscar_src = os.path.join(gt_source, "POSCAR")
        if os.path.exists(poscar_src):
            poscar_gt_dst = os.path.join(gt_work, "POSCAR")
            if not os.path.exists(poscar_gt_dst):
                os.symlink(os.path.abspath(poscar_src), poscar_gt_dst)

            poscar_pred_dst = os.path.join(pred_work, "POSCAR")
            if not os.path.exists(poscar_pred_dst):
                os.symlink(os.path.abspath(poscar_src), poscar_pred_dst)

        # overlap.h5
        overlap_src = os.path.join(gt_source, "overlap.h5")
        if os.path.exists(overlap_src):
            overlap_gt_dst = os.path.join(gt_work, "overlap.h5")
            if not os.path.exists(overlap_gt_dst):
                os.symlink(os.path.abspath(overlap_src), overlap_gt_dst)

            overlap_pred_dst = os.path.join(pred_work, "overlap.h5")
            if not os.path.exists(overlap_pred_dst):
                os.symlink(os.path.abspath(overlap_src), overlap_pred_dst)

        # GT hamiltonian.h5
        ham_gt_src = os.path.join(gt_source, "hamiltonian.h5")
        if os.path.exists(ham_gt_src):
            ham_gt_dst = os.path.join(gt_work, "hamiltonian.h5")
            if not os.path.exists(ham_gt_dst):
                os.symlink(os.path.abspath(ham_gt_src), ham_gt_dst)

        # Predicted hamiltonian.h5
        ham_pred_src = os.path.join(pred_source, "hamiltonian.h5")
        if os.path.exists(ham_pred_src):
            ham_pred_dst = os.path.join(pred_work, "hamiltonian.h5")
            if not os.path.exists(ham_pred_dst):
                os.symlink(os.path.abspath(ham_pred_src), ham_pred_dst)
        else:
            return (struct_name, False, f"Predicted hamiltonian not found: {ham_pred_src}")

        return (struct_name, True, "OK")

    except Exception as e:
        return (struct_name, False, str(e))


def main():
    parser = argparse.ArgumentParser(
        description="Prepare evaluation data by organizing GT and predicted Hamiltonian "
                    "files into a work directory."
    )
    parser.add_argument(
        "--occupation-file",
        type=str,
        required=True,
        help="Path to occupation list file (tab-separated: folder_name\\toccupation).",
    )
    parser.add_argument(
        "--gt-dir",
        type=str,
        required=True,
        help="Ground truth DeepH directory containing structure subdirectories.",
    )
    parser.add_argument(
        "--pred-dir",
        type=str,
        required=True,
        help="Prediction directory containing structure subdirectories with hamiltonian.h5.",
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        required=True,
        help="Output working directory to create the organized structure.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=64,
        help="Number of parallel workers (default: 64).",
    )
    args = parser.parse_args()

    # Validate inputs
    if not os.path.isfile(args.occupation_file):
        raise FileNotFoundError(f"Occupation file not found: {args.occupation_file}")
    if not os.path.isdir(args.gt_dir):
        raise FileNotFoundError(f"GT directory not found: {args.gt_dir}")
    if not os.path.isdir(args.pred_dir):
        raise FileNotFoundError(f"Prediction directory not found: {args.pred_dir}")

    os.makedirs(args.work_dir, exist_ok=True)

    # Load occupation mapping
    occupation_map = load_occupation_file(args.occupation_file)

    # Build task list
    tasks = []
    for struct_name, occupation in occupation_map.items():
        tasks.append({
            "struct_name": struct_name,
            "occupation": occupation,
            "gt_dir": args.gt_dir,
            "pred_dir": args.pred_dir,
            "work_dir": args.work_dir,
        })

    print(f"Processing {len(tasks)} structures with {args.workers} workers...")

    # Process in parallel
    with Pool(processes=args.workers) as pool:
        results = pool.map(process_single_structure, tasks)

    # Report results
    success_count = sum(1 for _, ok, _ in results if ok)
    fail_count = sum(1 for _, ok, _ in results if not ok)

    print(f"\nResults: {success_count} succeeded, {fail_count} failed")

    if fail_count > 0:
        print("\nFailed structures:")
        for struct_name, ok, msg in results:
            if not ok:
                print(f"  {struct_name}: {msg}")


if __name__ == "__main__":
    main()
