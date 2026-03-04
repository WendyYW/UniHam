"""
step4_calc_band.py - Calculate and compare band structures for GT and predicted Hamiltonians.

Uses the DeepH dock tool to compute band structures along high-symmetry k-paths
for both ground-truth and predicted Hamiltonian data. Supports automatic k-path
generation via pymatgen (KPathSeek) or a built-in fallback method.

Expected directory structure:
    <work_dir>/
        <structure_name>/
            gt/           # Ground-truth Hamiltonian data (with POSCAR)
            pred/         # Predicted Hamiltonian data

Usage:
    # Calculate and compare band structures for all structures:
    python step4_calc_band.py --work-dir /path/to/work_dir

    # Use simple k-path method instead of pymatgen:
    python step4_calc_band.py --work-dir /path/to/work_dir --no-pymatgen

    # Process specific structures with custom energy window:
    python step4_calc_band.py --work-dir /path/to/work_dir \
        --structures struct1 struct2 \
        --energy-window -5.0 5.0 \
        --kpoints-per-path 100

    # Test mode with a single structure:
    python step4_calc_band.py --work-dir /path/to/work_dir --test struct_name

    # Merge results from multiple runs:
    python step4_calc_band.py --work-dir /path/to/work_dir --merge-results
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


# ---------------------------------------------------------------------------
# K-path generation (pymatgen)
# ---------------------------------------------------------------------------

def generate_kpath_pymatgen(poscar_path, kpoints_per_path=50):
    """
    Generate a high-symmetry k-path using pymatgen's KPathSeek.

    Args:
        poscar_path: Path to the POSCAR file.
        kpoints_per_path: Number of k-points per path segment.

    Returns:
        Tuple of (kpoints, labels) where:
          - kpoints: numpy array of shape (N, 3) with fractional coordinates.
          - labels: list of (index, label) tuples for high-symmetry points.
        Returns (None, None) on failure.
    """
    try:
        from pymatgen.core.structure import Structure
        from pymatgen.symmetry.kpath import KPathSeek
    except ImportError:
        print("[ERROR] pymatgen is not installed. Use --no-pymatgen flag or install pymatgen.")
        return None, None

    try:
        structure = Structure.from_file(poscar_path)
        kpath_obj = KPathSeek(structure)

        # Extract k-path segments
        kpath = kpath_obj.kpath
        path_segments = kpath["path"]
        kpoints_dict = kpath["kpoints"]

        all_kpoints = []
        labels = []

        total_idx = 0
        for segment in path_segments:
            for i in range(len(segment) - 1):
                start_label = segment[i]
                end_label = segment[i + 1]
                start_kpt = np.array(kpoints_dict[start_label])
                end_kpt = np.array(kpoints_dict[end_label])

                # Generate interpolated k-points
                for j in range(kpoints_per_path):
                    t = j / (kpoints_per_path - 1) if kpoints_per_path > 1 else 0.0
                    kpt = start_kpt * (1 - t) + end_kpt * t
                    all_kpoints.append(kpt)

                # Record labels
                if total_idx == 0 or labels[-1][0] != total_idx:
                    labels.append((total_idx, start_label))
                labels.append((total_idx + kpoints_per_path - 1, end_label))
                total_idx += kpoints_per_path

        kpoints = np.array(all_kpoints)
        print(f"[INFO] Generated k-path with {len(kpoints)} points "
              f"using pymatgen KPathSeek.")
        return kpoints, labels

    except Exception as e:
        print(f"[ERROR] pymatgen k-path generation failed: {e}")
        traceback.print_exc()
        return None, None


# ---------------------------------------------------------------------------
# POSCAR reader and lattice analysis (for fallback k-path)
# ---------------------------------------------------------------------------

def read_poscar(poscar_path):
    """
    Read a POSCAR file and extract lattice vectors and atomic positions.

    Args:
        poscar_path: Path to the POSCAR file.

    Returns:
        Dictionary with keys:
          - comment: first line comment string
          - scale: universal scaling factor
          - lattice: 3x3 numpy array of lattice vectors (rows)
          - species: list of species names
          - counts: list of atom counts per species
          - selective_dynamics: bool
          - coord_type: 'Direct' or 'Cartesian'
          - positions: numpy array of atomic positions
        Returns None on failure.
    """
    try:
        with open(poscar_path, "r") as f:
            lines = [line.strip() for line in f.readlines()]

        comment = lines[0]
        scale = float(lines[1])

        lattice = np.zeros((3, 3))
        for i in range(3):
            lattice[i] = [float(x) for x in lines[2 + i].split()]
        lattice *= scale

        # Species names (VASP 5+ format)
        species_line = lines[5].split()
        try:
            counts = [int(x) for x in species_line]
            species = [f"Type{i}" for i in range(len(counts))]
            count_line_idx = 5
        except ValueError:
            species = species_line
            counts = [int(x) for x in lines[6].split()]
            count_line_idx = 6

        total_atoms = sum(counts)

        # Check for Selective Dynamics
        next_line_idx = count_line_idx + 1
        selective_dynamics = False
        if lines[next_line_idx][0].lower() == "s":
            selective_dynamics = True
            next_line_idx += 1

        coord_type = lines[next_line_idx]
        next_line_idx += 1

        positions = np.zeros((total_atoms, 3))
        for i in range(total_atoms):
            parts = lines[next_line_idx + i].split()
            positions[i] = [float(parts[j]) for j in range(3)]

        return {
            "comment": comment,
            "scale": scale,
            "lattice": lattice,
            "species": species,
            "counts": counts,
            "selective_dynamics": selective_dynamics,
            "coord_type": coord_type,
            "positions": positions,
        }
    except Exception as e:
        print(f"[ERROR] Failed to read POSCAR {poscar_path}: {e}")
        return None


def get_lattice_type(lattice):
    """
    Determine the lattice type from lattice vectors and return high-symmetry points.

    Uses lattice vector lengths and angles to classify the Bravais lattice as
    cubic (FCC, BCC, SC), hexagonal, tetragonal, orthorhombic, or monoclinic.

    Args:
        lattice: 3x3 numpy array of lattice vectors (rows).

    Returns:
        Tuple of (lattice_type_str, high_symmetry_points_dict).
    """
    a = np.linalg.norm(lattice[0])
    b = np.linalg.norm(lattice[1])
    c = np.linalg.norm(lattice[2])

    # Compute angles between lattice vectors
    cos_alpha = np.dot(lattice[1], lattice[2]) / (b * c)
    cos_beta = np.dot(lattice[0], lattice[2]) / (a * c)
    cos_gamma = np.dot(lattice[0], lattice[1]) / (a * b)

    alpha = np.degrees(np.arccos(np.clip(cos_alpha, -1, 1)))
    beta = np.degrees(np.arccos(np.clip(cos_beta, -1, 1)))
    gamma = np.degrees(np.arccos(np.clip(cos_gamma, -1, 1)))

    tol_len = 0.01  # relative tolerance for length comparison
    tol_ang = 1.0   # degree tolerance for angle comparison

    all_90 = (abs(alpha - 90) < tol_ang and abs(beta - 90) < tol_ang
              and abs(gamma - 90) < tol_ang)
    a_eq_b = abs(a - b) / max(a, b) < tol_len
    a_eq_c = abs(a - c) / max(a, c) < tol_len
    b_eq_c = abs(b - c) / max(b, c) < tol_len

    if all_90 and a_eq_b and a_eq_c:
        # Cubic - determine FCC/BCC/SC by volume
        vol = abs(np.linalg.det(lattice))
        vol_ratio = vol / (a ** 3)
        if abs(vol_ratio - 0.25) < 0.05:
            lattice_type = "fcc"
        elif abs(vol_ratio - 0.5) < 0.05:
            lattice_type = "bcc"
        else:
            lattice_type = "sc"
    elif abs(gamma - 120) < tol_ang and a_eq_b and all_90 is False:
        lattice_type = "hexagonal"
    elif abs(gamma - 60) < tol_ang and a_eq_b:
        lattice_type = "hexagonal"
    elif all_90 and a_eq_b and not a_eq_c:
        lattice_type = "tetragonal"
    elif all_90 and not a_eq_b and not a_eq_c:
        lattice_type = "orthorhombic"
    else:
        lattice_type = "monoclinic"

    # High-symmetry points for each lattice type
    hs_points = {
        "sc": {
            "G": [0.0, 0.0, 0.0],
            "X": [0.5, 0.0, 0.0],
            "M": [0.5, 0.5, 0.0],
            "R": [0.5, 0.5, 0.5],
        },
        "fcc": {
            "G": [0.0, 0.0, 0.0],
            "X": [0.5, 0.0, 0.5],
            "W": [0.5, 0.25, 0.75],
            "L": [0.5, 0.5, 0.5],
            "K": [0.375, 0.375, 0.75],
        },
        "bcc": {
            "G": [0.0, 0.0, 0.0],
            "H": [0.5, -0.5, 0.5],
            "N": [0.0, 0.0, 0.5],
            "P": [0.25, 0.25, 0.25],
        },
        "hexagonal": {
            "G": [0.0, 0.0, 0.0],
            "M": [0.5, 0.0, 0.0],
            "K": [1.0 / 3.0, 1.0 / 3.0, 0.0],
            "A": [0.0, 0.0, 0.5],
            "L": [0.5, 0.0, 0.5],
            "H": [1.0 / 3.0, 1.0 / 3.0, 0.5],
        },
        "tetragonal": {
            "G": [0.0, 0.0, 0.0],
            "X": [0.5, 0.0, 0.0],
            "M": [0.5, 0.5, 0.0],
            "Z": [0.0, 0.0, 0.5],
            "R": [0.5, 0.0, 0.5],
            "A": [0.5, 0.5, 0.5],
        },
        "orthorhombic": {
            "G": [0.0, 0.0, 0.0],
            "X": [0.5, 0.0, 0.0],
            "Y": [0.0, 0.5, 0.0],
            "Z": [0.0, 0.0, 0.5],
            "S": [0.5, 0.5, 0.0],
            "T": [0.0, 0.5, 0.5],
            "U": [0.5, 0.0, 0.5],
            "R": [0.5, 0.5, 0.5],
        },
        "monoclinic": {
            "G": [0.0, 0.0, 0.0],
            "X": [0.5, 0.0, 0.0],
            "Y": [0.0, 0.5, 0.0],
            "Z": [0.0, 0.0, 0.5],
            "B": [0.5, 0.0, 0.5],
            "D": [0.5, 0.5, 0.0],
        },
    }

    return lattice_type, hs_points.get(lattice_type, hs_points["monoclinic"])


def get_default_kpath(lattice_type):
    """
    Get the default k-path for a given lattice type.

    Args:
        lattice_type: String identifier of the lattice type
            (sc, fcc, bcc, hexagonal, tetragonal, orthorhombic, monoclinic).

    Returns:
        List of lists, where each inner list is a path segment of
        high-symmetry point labels.
    """
    paths = {
        "sc": [["G", "X", "M", "G", "R", "X"]],
        "fcc": [["G", "X", "W", "K", "G", "L"]],
        "bcc": [["G", "H", "N", "G", "P", "H"]],
        "hexagonal": [["G", "M", "K", "G", "A", "L", "H", "A"]],
        "tetragonal": [["G", "X", "M", "G", "Z", "R", "A", "Z"]],
        "orthorhombic": [["G", "X", "S", "Y", "G", "Z", "U", "R", "T", "Z"]],
        "monoclinic": [["G", "X", "D", "Y", "G", "Z", "B"]],
    }
    return paths.get(lattice_type, paths["monoclinic"])


def generate_kpath_simple(poscar_path, kpoints_per_path=50):
    """
    Generate a high-symmetry k-path using lattice type detection (fallback method).

    Does not require pymatgen. Determines lattice type from lattice vectors
    and uses predefined high-symmetry points and paths.

    Args:
        poscar_path: Path to the POSCAR file.
        kpoints_per_path: Number of k-points per path segment.

    Returns:
        Tuple of (kpoints, labels) where:
          - kpoints: numpy array of shape (N, 3) with fractional coordinates.
          - labels: list of (index, label) tuples for high-symmetry points.
        Returns (None, None) on failure.
    """
    poscar_data = read_poscar(poscar_path)
    if poscar_data is None:
        return None, None

    lattice = poscar_data["lattice"]
    lattice_type, hs_points = get_lattice_type(lattice)
    kpath_segments = get_default_kpath(lattice_type)

    print(f"[INFO] Detected lattice type: {lattice_type}")
    print(f"[INFO] High-symmetry points: {list(hs_points.keys())}")

    all_kpoints = []
    labels = []
    total_idx = 0

    for segment in kpath_segments:
        for i in range(len(segment) - 1):
            start_label = segment[i]
            end_label = segment[i + 1]

            if start_label not in hs_points or end_label not in hs_points:
                print(f"[WARNING] High-symmetry point not found: "
                      f"{start_label} or {end_label}")
                continue

            start_kpt = np.array(hs_points[start_label])
            end_kpt = np.array(hs_points[end_label])

            for j in range(kpoints_per_path):
                t = j / (kpoints_per_path - 1) if kpoints_per_path > 1 else 0.0
                kpt = start_kpt * (1 - t) + end_kpt * t
                all_kpoints.append(kpt)

            if total_idx == 0 or labels[-1][0] != total_idx:
                labels.append((total_idx, start_label))
            labels.append((total_idx + kpoints_per_path - 1, end_label))
            total_idx += kpoints_per_path

    if not all_kpoints:
        print("[ERROR] Failed to generate k-path.")
        return None, None

    kpoints = np.array(all_kpoints)
    print(f"[INFO] Generated k-path with {len(kpoints)} points "
          f"using simple method (lattice type: {lattice_type}).")
    return kpoints, labels


def generate_kpath_file(poscar_path, output_path, kpoints_per_path=50,
                        use_pymatgen=True):
    """
    Generate a k-path and write it to an HDF5 file for dock tool input.

    Tries pymatgen first (if enabled), then falls back to the simple method.

    Args:
        poscar_path: Path to the POSCAR file.
        output_path: Path to write the output kpath.h5 file.
        kpoints_per_path: Number of k-points per path segment.
        use_pymatgen: Whether to attempt using pymatgen.

    Returns:
        True on success, False on failure.
    """
    kpoints = None
    labels = None

    if use_pymatgen:
        kpoints, labels = generate_kpath_pymatgen(poscar_path, kpoints_per_path)

    if kpoints is None:
        print("[INFO] Falling back to simple k-path generation.")
        kpoints, labels = generate_kpath_simple(poscar_path, kpoints_per_path)

    if kpoints is None:
        print("[ERROR] All k-path generation methods failed.")
        return False

    # Write k-path to HDF5 file
    try:
        with h5py.File(output_path, "w") as f:
            f.create_dataset("kpoints", data=kpoints)
            # Store labels as attributes
            label_indices = [l[0] for l in labels]
            label_names = [l[1] for l in labels]
            f.create_dataset("label_indices", data=label_indices)
            # h5py requires bytes or fixed-length strings for string datasets
            dt = h5py.special_dtype(vlen=str)
            label_ds = f.create_dataset("label_names", (len(label_names),), dtype=dt)
            for i, name in enumerate(label_names):
                label_ds[i] = name

        print(f"[INFO] K-path written to {output_path} "
              f"({len(kpoints)} k-points, {len(labels)} labels)")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to write k-path file: {e}")
        return False


# ---------------------------------------------------------------------------
# Band structure calculation via dock
# ---------------------------------------------------------------------------

def run_calc_band(data_path, parallel_num=64):
    """
    Run band structure calculation using DeepH dock tool.

    Executes 'dock compute eigen calc-band' on the given data directory.

    Args:
        data_path: Path to the Hamiltonian data directory (gt or pred).
        parallel_num: Number of parallel cores to use.

    Returns:
        True if the calculation succeeded, False otherwise.
    """
    cmd = [
        "dock", "compute", "eigen", "calc-band",
        "--input_dir", data_path,
        "--parallel_num", str(parallel_num),
    ]

    print(f"[INFO] Running band calculation: {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd,
            cwd=data_path,
            capture_output=True,
            text=True,
            timeout=3600,
        )
        if result.returncode != 0:
            print(f"[ERROR] Band calculation failed for {data_path}")
            print(f"  stdout: {result.stdout[-500:]}" if result.stdout else "")
            print(f"  stderr: {result.stderr[-500:]}" if result.stderr else "")
            return False
        print(f"[INFO] Band calculation completed for {data_path}")
        return True
    except subprocess.TimeoutExpired:
        print(f"[ERROR] Band calculation timed out for {data_path}")
        return False
    except FileNotFoundError:
        print("[ERROR] 'dock' command not found. Make sure DeepH is installed and in PATH.")
        return False
    except Exception as e:
        print(f"[ERROR] Band calculation failed for {data_path}: {e}")
        return False


def run_plot_band(data_path, energy_window=(-3.0, 3.0)):
    """
    Run band structure plotting using DeepH dock tool.

    Executes 'dock compute eigen plot-band' to generate band structure plots.

    Args:
        data_path: Path to the Hamiltonian data directory.
        energy_window: Tuple of (min, max) energy relative to Fermi level in eV.

    Returns:
        True if the plotting succeeded, False otherwise.
    """
    cmd = [
        "dock", "compute", "eigen", "plot-band",
        "--input_dir", data_path,
        "--energy_window", str(energy_window[0]), str(energy_window[1]),
    ]

    print(f"[INFO] Running band plotting: {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd,
            cwd=data_path,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode != 0:
            print(f"[WARNING] Band plotting failed for {data_path}")
            print(f"  stderr: {result.stderr[-300:]}" if result.stderr else "")
            return False
        print(f"[INFO] Band plotting completed for {data_path}")
        return True
    except Exception as e:
        print(f"[WARNING] Band plotting failed for {data_path}: {e}")
        return False


# ---------------------------------------------------------------------------
# Band data loading and comparison
# ---------------------------------------------------------------------------

def load_band_data(data_path):
    """
    Load band structure data from an HDF5 file.

    Handles multiple key naming conventions that may appear in different
    versions of the dock tool output:
      - kpoints/eigenvalues
      - kpoints/bands
      - k_points/eigenvalues
      - kpath/eigenvalues

    Args:
        data_path: Path to the directory containing band.h5.

    Returns:
        Tuple of (kpoints, eigenvalues) as numpy arrays, or (None, None) on failure.
        eigenvalues shape: (num_kpoints, num_bands)
    """
    band_file = os.path.join(data_path, "band.h5")
    if not os.path.exists(band_file):
        print(f"[ERROR] Band file not found: {band_file}")
        return None, None

    try:
        with h5py.File(band_file, "r") as f:
            # Try different key naming conventions for k-points
            kpoint_keys = ["kpoints", "k_points", "kpath"]
            eigenvalue_keys = ["eigenvalues", "bands", "band_data"]

            kpoints = None
            eigenvalues = None

            for kk in kpoint_keys:
                if kk in f:
                    kpoints = np.array(f[kk])
                    break

            for ek in eigenvalue_keys:
                if ek in f:
                    eigenvalues = np.array(f[ek])
                    break

            if kpoints is None or eigenvalues is None:
                available_keys = list(f.keys())
                print(f"[ERROR] Could not find expected keys in {band_file}")
                print(f"  Available keys: {available_keys}")

                # Try to load by position if standard keys not found
                all_keys = list(f.keys())
                if len(all_keys) >= 2:
                    print(f"[INFO] Attempting to load first two datasets: "
                          f"{all_keys[0]}, {all_keys[1]}")
                    d0 = np.array(f[all_keys[0]])
                    d1 = np.array(f[all_keys[1]])
                    # Heuristic: kpoints usually have shape (N,3), eigenvalues (N,M)
                    if d0.ndim == 2 and d0.shape[1] == 3:
                        kpoints, eigenvalues = d0, d1
                    elif d1.ndim == 2 and d1.shape[1] == 3:
                        kpoints, eigenvalues = d1, d0
                    else:
                        return None, None

            if kpoints is None or eigenvalues is None:
                return None, None

            print(f"[INFO] Loaded band data from {band_file}: "
                  f"kpoints shape={kpoints.shape}, eigenvalues shape={eigenvalues.shape}")
            return kpoints, eigenvalues

    except Exception as e:
        print(f"[ERROR] Failed to load band file {band_file}: {e}")
        return None, None


def compare_bands(gt_path, pred_path, energy_window=(-3.0, 3.0)):
    """
    Compare ground-truth and predicted band structures.

    Computes error metrics in meV for bands within the specified energy window
    relative to the Fermi level:
      - MAE (Mean Absolute Error)
      - RMSE (Root Mean Squared Error)
      - Max absolute error
      - Per-band MAE and RMSE

    Args:
        gt_path: Path to the ground-truth data directory.
        pred_path: Path to the predicted data directory.
        energy_window: Tuple of (min, max) energy relative to Fermi level in eV.

    Returns:
        Dictionary of comparison metrics, or None on failure.
    """
    gt_kpoints, gt_eigenvalues = load_band_data(gt_path)
    pred_kpoints, pred_eigenvalues = load_band_data(pred_path)

    if gt_eigenvalues is None or pred_eigenvalues is None:
        return None

    # Ensure shapes match
    if gt_eigenvalues.shape != pred_eigenvalues.shape:
        print(f"[WARNING] Shape mismatch: GT {gt_eigenvalues.shape} vs "
              f"Pred {pred_eigenvalues.shape}")
        # Try to align by taking the minimum dimensions
        min_kpts = min(gt_eigenvalues.shape[0], pred_eigenvalues.shape[0])
        min_bands = min(gt_eigenvalues.shape[1], pred_eigenvalues.shape[1])
        gt_eigenvalues = gt_eigenvalues[:min_kpts, :min_bands]
        pred_eigenvalues = pred_eigenvalues[:min_kpts, :min_bands]
        print(f"[INFO] Truncated to shape: ({min_kpts}, {min_bands})")

    num_kpts, num_bands = gt_eigenvalues.shape

    # Apply energy window filter
    # Compute per-band mean energy to filter bands within the window
    gt_band_means = np.mean(gt_eigenvalues, axis=0)
    in_window = (gt_band_means >= energy_window[0]) & (gt_band_means <= energy_window[1])
    num_bands_in_window = int(np.sum(in_window))

    if num_bands_in_window == 0:
        print(f"[WARNING] No bands found within energy window "
              f"{energy_window}. Using all bands.")
        in_window = np.ones(num_bands, dtype=bool)
        num_bands_in_window = num_bands

    gt_filtered = gt_eigenvalues[:, in_window]
    pred_filtered = pred_eigenvalues[:, in_window]

    # Compute errors (convert eV to meV)
    diff_eV = pred_filtered - gt_filtered
    diff_meV = diff_eV * 1000.0  # Convert to meV
    abs_diff_meV = np.abs(diff_meV)

    mae_meV = float(np.mean(abs_diff_meV))
    rmse_meV = float(np.sqrt(np.mean(diff_meV ** 2)))
    max_error_meV = float(np.max(abs_diff_meV))

    # Per-band metrics
    per_band_mae_meV = [float(np.mean(np.abs(diff_meV[:, i])))
                        for i in range(num_bands_in_window)]
    per_band_rmse_meV = [float(np.sqrt(np.mean(diff_meV[:, i] ** 2)))
                         for i in range(num_bands_in_window)]

    # Also compute in eV for reference
    mae_eV = float(np.mean(np.abs(diff_eV)))
    rmse_eV = float(np.sqrt(np.mean(diff_eV ** 2)))

    results = {
        "mae_meV": mae_meV,
        "rmse_meV": rmse_meV,
        "max_error_meV": max_error_meV,
        "mae_eV": mae_eV,
        "rmse_eV": rmse_eV,
        "num_kpoints": num_kpts,
        "num_bands_total": num_bands,
        "num_bands_in_window": num_bands_in_window,
        "energy_window": list(energy_window),
        "per_band_mae_meV": per_band_mae_meV,
        "per_band_rmse_meV": per_band_rmse_meV,
    }

    print(f"[INFO] Band comparison results:")
    print(f"  MAE:        {mae_meV:.2f} meV ({mae_eV:.6f} eV)")
    print(f"  RMSE:       {rmse_meV:.2f} meV ({rmse_eV:.6f} eV)")
    print(f"  Max Error:  {max_error_meV:.2f} meV")
    print(f"  Bands in window: {num_bands_in_window}/{num_bands}")
    print(f"  K-points: {num_kpts}")

    return results


# ---------------------------------------------------------------------------
# Structure processing pipeline
# ---------------------------------------------------------------------------

def process_structure(struct_name, work_dir, parallel_num=64,
                      energy_window=(-3.0, 3.0), kpoints_per_path=50,
                      use_pymatgen=True):
    """
    Full band structure pipeline for a single structure.

    Steps:
      1. Generate k-path from POSCAR (if kpath.h5 does not exist).
      2. Compute band structure for GT and Pred (if band.h5 does not exist).
      3. Optionally plot band structures.
      4. Compare GT vs Pred band structures.

    Args:
        struct_name: Name of the structure subdirectory.
        work_dir: Base working directory.
        parallel_num: Number of parallel cores for dock.
        energy_window: Tuple of (min, max) energy relative to Fermi level.
        kpoints_per_path: Number of k-points per high-symmetry path segment.
        use_pymatgen: Whether to use pymatgen for k-path generation.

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
        "kpath_generated": False,
        "gt_band_computed": False,
        "pred_band_computed": False,
        "comparison": None,
    }

    # Step 1: Generate k-path
    # Look for POSCAR in gt directory (or structure root)
    poscar_path = None
    for candidate in [
        os.path.join(gt_path, "POSCAR"),
        os.path.join(struct_dir, "POSCAR"),
        os.path.join(gt_path, "structure.vasp"),
        os.path.join(struct_dir, "structure.vasp"),
    ]:
        if os.path.exists(candidate):
            poscar_path = candidate
            break

    if poscar_path is None:
        print(f"[ERROR] No POSCAR found for {struct_name}")
        return result

    # Generate kpath for both gt and pred directories
    for data_path in [gt_path, pred_path]:
        kpath_file = os.path.join(data_path, "kpath.h5")
        if os.path.exists(kpath_file):
            print(f"[INFO] K-path file already exists: {kpath_file}")
            result["kpath_generated"] = True
        else:
            print(f"[INFO] Generating k-path for {data_path}")
            success = generate_kpath_file(
                poscar_path, kpath_file,
                kpoints_per_path=kpoints_per_path,
                use_pymatgen=use_pymatgen,
            )
            if success:
                result["kpath_generated"] = True
            else:
                print(f"[ERROR] Failed to generate k-path for {data_path}")
                return result

    # Step 2: Compute band structures
    gt_band_file = os.path.join(gt_path, "band.h5")
    if os.path.exists(gt_band_file):
        print(f"[INFO] GT band file already exists, skipping calculation.")
        result["gt_band_computed"] = True
    else:
        print(f"[INFO] Computing GT band structure...")
        success = run_calc_band(gt_path, parallel_num=parallel_num)
        result["gt_band_computed"] = success

    pred_band_file = os.path.join(pred_path, "band.h5")
    if os.path.exists(pred_band_file):
        print(f"[INFO] Pred band file already exists, skipping calculation.")
        result["pred_band_computed"] = True
    else:
        print(f"[INFO] Computing Pred band structure...")
        success = run_calc_band(pred_path, parallel_num=parallel_num)
        result["pred_band_computed"] = success

    # Step 3: Plot band structures (best-effort, non-blocking)
    for data_path in [gt_path, pred_path]:
        if os.path.exists(os.path.join(data_path, "band.h5")):
            run_plot_band(data_path, energy_window=energy_window)

    # Step 4: Compare band structures
    if os.path.exists(gt_band_file) and os.path.exists(pred_band_file):
        print(f"[INFO] Comparing GT and Pred band structures...")
        comparison = compare_bands(gt_path, pred_path, energy_window=energy_window)
        result["comparison"] = comparison
    else:
        print(f"[WARNING] Cannot compare: missing band files.")

    # Save per-structure result
    result_file = os.path.join(struct_dir, "band_comparison_result.json")
    try:
        with open(result_file, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[INFO] Results saved to {result_file}")
    except Exception as e:
        print(f"[WARNING] Failed to save result file: {e}")

    return result


# ---------------------------------------------------------------------------
# Merge results
# ---------------------------------------------------------------------------

def merge_results(work_dir):
    """
    Merge per-structure band comparison results into a single summary file.

    Scans all structure subdirectories for band_comparison_result.json files
    and aggregates them into a summary with overall statistics (in meV).

    Args:
        work_dir: Base working directory containing structure subdirectories.
    """
    all_results = []
    struct_dirs = sorted([
        d for d in os.listdir(work_dir)
        if os.path.isdir(os.path.join(work_dir, d))
    ])

    for struct_name in struct_dirs:
        result_file = os.path.join(work_dir, struct_name, "band_comparison_result.json")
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
    max_error_values = []

    for r in all_results:
        comp = r.get("comparison")
        if comp is not None:
            mae_val = comp.get("mae_meV")
            rmse_val = comp.get("rmse_meV")
            max_val = comp.get("max_error_meV")
            if mae_val is not None and not np.isnan(mae_val):
                mae_values.append(mae_val)
            if rmse_val is not None and not np.isnan(rmse_val):
                rmse_values.append(rmse_val)
            if max_val is not None and not np.isnan(max_val):
                max_error_values.append(max_val)

    summary = {
        "total_structures": len(struct_dirs),
        "results_found": len(all_results),
        "successful_comparisons": len(mae_values),
        "statistics": {},
        "per_structure": all_results,
    }

    if mae_values:
        summary["statistics"] = {
            "mae_meV": {
                "mean": float(np.mean(mae_values)),
                "std": float(np.std(mae_values)),
                "min": float(np.min(mae_values)),
                "max": float(np.max(mae_values)),
                "median": float(np.median(mae_values)),
            },
            "rmse_meV": {
                "mean": float(np.mean(rmse_values)),
                "std": float(np.std(rmse_values)),
                "min": float(np.min(rmse_values)),
                "max": float(np.max(rmse_values)),
                "median": float(np.median(rmse_values)),
            },
            "max_error_meV": {
                "mean": float(np.mean(max_error_values)),
                "std": float(np.std(max_error_values)),
                "min": float(np.min(max_error_values)),
                "max": float(np.max(max_error_values)),
                "median": float(np.median(max_error_values)),
            },
        }

    output_file = os.path.join(work_dir, "band_comparison_summary.json")
    with open(output_file, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Band Comparison Summary")
    print(f"{'='*60}")
    print(f"Total structures:       {summary['total_structures']}")
    print(f"Results found:          {summary['results_found']}")
    print(f"Successful comparisons: {summary['successful_comparisons']}")
    if mae_values:
        stats = summary["statistics"]
        print(f"MAE (meV)  - mean: {stats['mae_meV']['mean']:.2f}, "
              f"std: {stats['mae_meV']['std']:.2f}, "
              f"median: {stats['mae_meV']['median']:.2f}")
        print(f"RMSE (meV) - mean: {stats['rmse_meV']['mean']:.2f}, "
              f"std: {stats['rmse_meV']['std']:.2f}, "
              f"median: {stats['rmse_meV']['median']:.2f}")
        print(f"Max Error (meV) - mean: {stats['max_error_meV']['mean']:.2f}, "
              f"std: {stats['max_error_meV']['std']:.2f}")
    print(f"\nSummary saved to: {output_file}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Calculate and compare band structures for GT and predicted "
                    "Hamiltonians using DeepH dock tool.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python step4_calc_band.py --work-dir /path/to/work_dir\n"
            "  python step4_calc_band.py --work-dir /path/to/work_dir "
            "--no-pymatgen\n"
            "  python step4_calc_band.py --work-dir /path/to/work_dir "
            "--test struct_name\n"
            "  python step4_calc_band.py --work-dir /path/to/work_dir "
            "--merge-results\n"
        ),
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        required=True,
        help="Working directory containing structure subdirectories, "
             "each with gt/ and pred/ folders.",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=64,
        help="Number of parallel cores per band calculation (default: 64).",
    )
    parser.add_argument(
        "--energy-window",
        type=float,
        nargs=2,
        default=[-3.0, 3.0],
        metavar=("E_MIN", "E_MAX"),
        help="Energy window relative to Fermi level in eV for band comparison "
             "(default: -3.0 3.0).",
    )
    parser.add_argument(
        "--kpoints-per-path",
        type=int,
        default=50,
        help="Number of k-points per high-symmetry path segment (default: 50).",
    )
    parser.add_argument(
        "--no-pymatgen",
        action="store_true",
        help="Disable pymatgen for k-path generation; use simple lattice-based method.",
    )
    parser.add_argument(
        "--structures",
        type=str,
        nargs="+",
        default=None,
        help="Specific structure names to process. If not given, all subdirectories "
             "are processed.",
    )
    parser.add_argument(
        "--merge-results",
        action="store_true",
        help="Merge per-structure result JSON files into a summary instead of computing.",
    )
    parser.add_argument(
        "--test",
        type=str,
        default=None,
        metavar="STRUCT_NAME",
        help="Test mode: process only the specified single structure.",
    )

    args = parser.parse_args()

    work_dir = os.path.abspath(args.work_dir)
    if not os.path.isdir(work_dir):
        print(f"[ERROR] Working directory not found: {work_dir}")
        sys.exit(1)

    use_pymatgen = not args.no_pymatgen
    energy_window = tuple(args.energy_window)

    # Merge mode
    if args.merge_results:
        merge_results(work_dir)
        return

    # Determine structures to process
    if args.test:
        structures = [args.test]
    elif args.structures:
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
    print(f"[INFO] Energy window: {list(energy_window)} eV")
    print(f"[INFO] K-points per path: {args.kpoints_per_path}")
    print(f"[INFO] Use pymatgen: {use_pymatgen}")
    print(f"[INFO] Parallel cores: {args.parallel}")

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
                energy_window=energy_window,
                kpoints_per_path=args.kpoints_per_path,
                use_pymatgen=use_pymatgen,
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
