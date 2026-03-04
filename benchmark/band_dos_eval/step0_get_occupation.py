"""
step0_get_occupation.py - Extract occupation numbers from OpenMX output files.

Scans a base directory containing structure subdirectories, finds OpenMX .out
files in each, and extracts the "Number of States" value using regex matching.
Results are written to a text file with format: folder_name\toccupation_number

Usage:
    python step0_get_occupation.py \
        --data-dir /path/to/structure_dirs \
        --output occupation_list.txt \
        --workers 64
"""

import argparse
import os
import re
from multiprocessing import Pool
from functools import partial


def process_folder(folder_name, data_dir):
    """
    Process a single structure folder to extract the occupation number.

    Searches for .out files within data_dir/folder_name/ and extracts the
    "Number of States" value from the first matching file.

    Args:
        folder_name: Name of the structure subdirectory.
        data_dir: Base directory containing all structure subdirectories.

    Returns:
        Tuple of (folder_name, occupation_number_str) on success,
        or (folder_name, None) on failure.
    """
    folder_path = os.path.join(data_dir, folder_name)
    if not os.path.isdir(folder_path):
        return (folder_name, None)

    # Find .out files in the folder
    out_files = [f for f in os.listdir(folder_path) if f.endswith(".out")]
    if not out_files:
        print(f"[WARNING] No .out file found in {folder_path}")
        return (folder_name, None)

    out_file_path = os.path.join(folder_path, out_files[0])

    try:
        with open(out_file_path, "r") as f:
            content = f.read()
    except Exception as e:
        print(f"[ERROR] Failed to read {out_file_path}: {e}")
        return (folder_name, None)

    # Extract "Number of States" using regex
    pattern = r"Number of States\s*(\d+\.\d+)"
    match = re.search(pattern, content)
    if match:
        occupation = match.group(1)
        return (folder_name, occupation)
    else:
        print(f"[WARNING] 'Number of States' not found in {out_file_path}")
        return (folder_name, None)


def get_occupation_list_parallel(data_dir, output_path, workers):
    """
    Extract occupation numbers from all structure subdirectories in parallel.

    Args:
        data_dir: Base directory containing structure subdirectories.
        output_path: Path to write the output file.
        workers: Number of parallel worker processes.
    """
    # List all subdirectories
    folder_names = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    ])

    print(f"Found {len(folder_names)} subdirectories in {data_dir}")

    # Process in parallel
    func = partial(process_folder, data_dir=data_dir)
    with Pool(processes=workers) as pool:
        results = pool.map(func, folder_names)

    # Write results
    success_count = 0
    with open(output_path, "w") as f:
        for folder_name, occupation in results:
            if occupation is not None:
                f.write(f"{folder_name}\t{occupation}\n")
                success_count += 1

    print(f"Wrote {success_count}/{len(folder_names)} entries to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract 'Number of States' (occupation number) from OpenMX .out files."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Base directory containing structure subdirectories with .out files.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="occupation_list.txt",
        help="Output file path (default: occupation_list.txt).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=64,
        help="Number of parallel workers (default: 64).",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.data_dir):
        raise FileNotFoundError(f"Data directory not found: {args.data_dir}")

    get_occupation_list_parallel(args.data_dir, args.output, args.workers)


if __name__ == "__main__":
    main()
