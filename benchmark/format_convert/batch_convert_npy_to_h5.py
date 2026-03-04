#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
batch_convert_npy_to_h5.py -- Batch convert prediction NPY files to DeepH H5 format

Iterates over all structure subdirectories in the prediction directory, locates
the latest version_* folder containing the predicted Hamiltonian NPY file, and
invokes npy_to_deeph_h5.py as a subprocess for each structure to perform the
conversion. Uses ProcessPoolExecutor for parallel processing.

Usage:
    python batch_convert_npy_to_h5.py \
        --pred-dir /path/to/predictions \
        --deeph-ref-dir /path/to/deeph_reference \
        --graph-data-dir /path/to/graph_data \
        --output-dir /path/to/output_h5 \
        --converter-script /path/to/npy_to_deeph_h5.py \
        --nao-max 26 --workers 64

    # Dry-run mode (only list files to process):
    python batch_convert_npy_to_h5.py \
        --pred-dir /path/to/predictions \
        --deeph-ref-dir /path/to/deeph_reference \
        --graph-data-dir /path/to/graph_data \
        --output-dir /path/to/output_h5 \
        --converter-script /path/to/npy_to_deeph_h5.py \
        --dry-run
"""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def find_latest_version(struct_dir):
    """Find the latest version_* directory inside a structure directory.

    Looks for subdirectories matching the pattern ``version_<N>`` and returns
    the one with the highest numeric suffix.

    Parameters
    ----------
    struct_dir : str
        Path to the structure directory.

    Returns
    -------
    str or None
        Absolute path to the latest version directory, or None if not found.
    """
    version_dirs = []
    if not os.path.isdir(struct_dir):
        return None
    for entry in os.listdir(struct_dir):
        if entry.startswith("version_"):
            try:
                ver_num = int(entry.split("_", 1)[1])
                version_dirs.append((ver_num, entry))
            except (ValueError, IndexError):
                continue
    if not version_dirs:
        return None
    version_dirs.sort(key=lambda x: x[0])
    return os.path.join(struct_dir, version_dirs[-1][1])


def find_npy_file(version_dir, npy_type="prediction"):
    """Find the Hamiltonian NPY file inside a version directory.

    Parameters
    ----------
    version_dir : str
        Path to the version_* directory.
    npy_type : str
        Either ``"prediction"`` or ``"target"``. Determines which filename
        pattern to search for.

    Returns
    -------
    str or None
        Absolute path to the NPY file, or None if not found.
    """
    if npy_type == "prediction":
        candidates = [
            "prediction_hamiltonian_rank0.npy",
            "prediction_hamiltonian.npy",
        ]
    else:
        candidates = [
            "target_hamiltonian_rank0.npy",
            "target_hamiltonian.npy",
        ]

    for fname in candidates:
        fpath = os.path.join(version_dir, fname)
        if os.path.isfile(fpath):
            return fpath
    return None


# ---------------------------------------------------------------------------
# Per-structure conversion
# ---------------------------------------------------------------------------

def convert_one_structure(struct_name, pred_dir, deeph_ref_dir,
                          graph_data_dir, output_dir, converter_script,
                          nao_max, npy_type):
    """Convert a single structure's NPY file to H5 format.

    Locates the latest version directory, finds the NPY file, and calls
    ``npy_to_deeph_h5.py`` as a subprocess.

    Parameters
    ----------
    struct_name : str
        Name of the structure subdirectory.
    pred_dir : str
        Prediction directory containing structure subdirectories.
    deeph_ref_dir : str
        DeepH reference directory.
    graph_data_dir : str
        Graph data directory.
    output_dir : str
        Output directory for converted H5 files.
    converter_script : str
        Path to the npy_to_deeph_h5.py script.
    nao_max : int
        Maximum number of atomic orbitals.
    npy_type : str
        Either ``"prediction"`` or ``"target"``.

    Returns
    -------
    dict
        Result dictionary with keys: ``structure``, and either ``output``
        on success or ``error`` on failure.
    """
    result = {"structure": struct_name}

    # Locate the latest version directory
    struct_pred_dir = os.path.join(pred_dir, struct_name)
    latest_version = find_latest_version(struct_pred_dir)

    if latest_version is None:
        # If no version directories, try the structure directory itself
        npy_path = find_npy_file(struct_pred_dir, npy_type)
        if npy_path is None:
            result["error"] = "No version_* directory and no NPY file found"
            return result
    else:
        npy_path = find_npy_file(latest_version, npy_type)
        if npy_path is None:
            result["error"] = f"No NPY file in {os.path.basename(latest_version)}"
            return result

    # Build paths for the converter
    deeph_ref_path = os.path.join(deeph_ref_dir, struct_name)
    graph_data_path = os.path.join(graph_data_dir, struct_name)
    out_struct_dir = os.path.join(output_dir, struct_name)
    os.makedirs(out_struct_dir, exist_ok=True)
    output_h5 = os.path.join(out_struct_dir, "hamiltonian.h5")

    # Build the subprocess command
    cmd = [
        sys.executable, converter_script,
        "--npy", npy_path,
        "--deeph-ref", deeph_ref_path,
        "--graph-data", graph_data_path,
        "--nao-max", str(nao_max),
        "--output", output_h5,
    ]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode != 0:
            stderr_msg = proc.stderr.strip() if proc.stderr else "unknown error"
            result["error"] = f"Converter failed (rc={proc.returncode}): {stderr_msg}"
        else:
            result["output"] = output_h5
    except subprocess.TimeoutExpired:
        result["error"] = "Converter timed out (300s)"
    except Exception as exc:
        result["error"] = str(exc)

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Batch convert prediction NPY files to DeepH H5 format"
    )
    parser.add_argument(
        "--pred-dir", required=True,
        help="Prediction directory containing structure subdirectories."
    )
    parser.add_argument(
        "--deeph-ref-dir", required=True,
        help="DeepH reference directory containing structure subdirectories."
    )
    parser.add_argument(
        "--graph-data-dir", required=True,
        help="Graph data directory containing structure subdirectories."
    )
    parser.add_argument(
        "--output-dir", required=True,
        help="Output directory for converted H5 files."
    )
    parser.add_argument(
        "--converter-script", required=True,
        help="Path to the npy_to_deeph_h5.py converter script."
    )
    parser.add_argument(
        "--nao-max", type=int, default=26,
        help="Maximum number of atomic orbitals (default: 26)."
    )
    parser.add_argument(
        "--workers", type=int, default=64,
        help="Number of parallel workers (default: 64)."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Only show which files would be processed; do not convert."
    )
    parser.add_argument(
        "--npy-type", choices=["prediction", "target"], default="prediction",
        help="Type of NPY file to look for: prediction or target (default: prediction)."
    )
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Only process the first N structures; 0 means all (default: 0)."
    )
    args = parser.parse_args()

    pred_dir = os.path.abspath(args.pred_dir)
    deeph_ref_dir = os.path.abspath(args.deeph_ref_dir)
    graph_data_dir = os.path.abspath(args.graph_data_dir)
    output_dir = os.path.abspath(args.output_dir)
    converter_script = os.path.abspath(args.converter_script)

    # Validate inputs
    if not os.path.isdir(pred_dir):
        print(f"[ERROR] Prediction directory not found: {pred_dir}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isdir(deeph_ref_dir):
        print(f"[ERROR] DeepH reference directory not found: {deeph_ref_dir}",
              file=sys.stderr)
        sys.exit(1)
    if not os.path.isdir(graph_data_dir):
        print(f"[ERROR] Graph data directory not found: {graph_data_dir}",
              file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(converter_script):
        print(f"[ERROR] Converter script not found: {converter_script}",
              file=sys.stderr)
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    # Collect structure subdirectories from prediction directory
    struct_names = sorted([
        d for d in os.listdir(pred_dir)
        if os.path.isdir(os.path.join(pred_dir, d))
    ])

    if args.limit > 0:
        struct_names = struct_names[: args.limit]

    total = len(struct_names)
    print(f"Found {total} structures in prediction directory.")
    print(f"Converter script: {converter_script}")
    print(f"NAO max: {args.nao_max}, NPY type: {args.npy_type}")
    print(f"Output directory: {output_dir}")

    # --- Dry-run mode ---
    if args.dry_run:
        print(f"\n[DRY RUN] Listing structures and their NPY files:")
        found = 0
        missing = 0
        for sname in struct_names:
            struct_pred_dir = os.path.join(pred_dir, sname)
            latest = find_latest_version(struct_pred_dir)
            if latest is not None:
                npy = find_npy_file(latest, args.npy_type)
            else:
                npy = find_npy_file(struct_pred_dir, args.npy_type)
            if npy:
                print(f"  [OK]    {sname} -> {npy}")
                found += 1
            else:
                print(f"  [MISS]  {sname}")
                missing += 1
        print(f"\nSummary: {found} found, {missing} missing, {total} total")
        return

    # --- Run conversions in parallel ---
    results_ok = []
    results_err = []
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        future_map = {
            executor.submit(
                convert_one_structure,
                sname,
                pred_dir,
                deeph_ref_dir,
                graph_data_dir,
                output_dir,
                converter_script,
                args.nao_max,
                args.npy_type,
            ): sname
            for sname in struct_names
        }

        for i, future in enumerate(as_completed(future_map), start=1):
            res = future.result()
            if "error" in res:
                results_err.append(res)
            else:
                results_ok.append(res)

            if i % 200 == 0 or i == total:
                elapsed = time.time() - t0
                print(f"  Progress: {i}/{total}  Elapsed: {elapsed:.1f}s")

    # --- Report ---
    elapsed_total = time.time() - t0
    print(f"\n===== Conversion complete =====")
    print(f"Success: {len(results_ok)}  |  Failed: {len(results_err)}  |  "
          f"Total: {total}  |  Time: {elapsed_total:.1f}s")

    if results_err:
        print(f"\n--- Failed structures (first 30) ---")
        for e in results_err[:30]:
            print(f"  {e['structure']}: {e.get('error', 'unknown')}")


if __name__ == "__main__":
    main()
