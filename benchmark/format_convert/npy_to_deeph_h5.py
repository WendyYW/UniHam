#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
npy_to_deeph_h5.py -- Convert NPY Hamiltonian files to DeepH H5 format

Core converter for the UniHam benchmark. Converts predicted or target
Hamiltonian matrices stored in NPY format into the HDF5 format expected
by DeepH for downstream evaluation (band structure, DOS, etc.).

Supports two conversion modes:
  1. scfout mode:  Uses OpenMX .scfout binary + .dat output to define
                   the atom-pair ordering and basis information.
  2. DeepH-ref mode:  Uses an existing DeepH reference directory
                      (containing HS.json / info.json / graph data)
                      to define atom-pair ordering.

Usage:
    # Mode 1: Using scfout files
    python npy_to_deeph_h5.py \
        --npy /path/to/hamiltonian.npy \
        --scfout /path/to/structure.scfout \
        --openmx-dat /path/to/structure.dat \
        --nao-max 26 \
        --output hamiltonian.h5

    # Mode 2: Using DeepH reference directory
    python npy_to_deeph_h5.py \
        --npy /path/to/hamiltonian.npy \
        --deeph-ref /path/to/deeph_reference/structure \
        --graph-data /path/to/graph_data/structure \
        --nao-max 26 \
        --output hamiltonian.h5
"""

import argparse
import json
import os
import struct
import sys

import h5py
import numpy as np

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
BOHR_TO_ANGSTROM = 0.529177249
HARTREE_TO_EV = 27.2113961

# Version constant for the scfout binary reader
SCFOUT_VERSION = 3


# ---------------------------------------------------------------------------
# Orbital basis transformation: OpenMX ordering -> Wikipedia (standard) ordering
# ---------------------------------------------------------------------------

def BASIS_TRANS_OPENMX2WIKI(ll):
    """Return the transformation matrix from OpenMX orbital ordering to the
    standard (Wikipedia / DeepH) ordering for angular momentum quantum
    number ``ll``.

    The OpenMX code stores real spherical harmonics in a non-standard order.
    This function provides the permutation/sign-change matrix to convert
    from the OpenMX convention to the standard m = -l, -l+1, ..., l-1, l
    ordering used by DeepH.

    Parameters
    ----------
    ll : int
        Angular momentum quantum number (0 = s, 1 = p, 2 = d, 3 = f).

    Returns
    -------
    numpy.ndarray
        Square transformation matrix of shape (2*ll+1, 2*ll+1).
    """
    if ll == 0:
        # s orbital: trivial
        return np.eye(1)
    elif ll == 1:
        # p orbitals: OpenMX order (px, py, pz) -> standard (p-1, p0, p+1) = (py, pz, px)
        return np.array([
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 0],
        ], dtype=np.float64)
    elif ll == 2:
        # d orbitals: OpenMX -> standard ordering
        # OpenMX: d3z^2-r^2, dx^2-y^2, dxy, dxz, dyz
        # Standard (m=-2,-1,0,1,2): dxy, dyz, d3z^2-r^2, dxz, dx^2-y^2
        return np.array([
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 1, 0, 0, 0],
        ], dtype=np.float64)
    elif ll == 3:
        # f orbitals: OpenMX -> standard ordering
        # OpenMX: f5z^2-3r^2, f5xz^2-xr^2, f5yz^2-yr^2, fzx^2-zy^2,
        #         fxyz, fx^3-3xy^2, f3yx^2-y^3
        # Standard (m=-3..+3): f3yx^2-y^3, fxyz, f5yz^2-yr^2, f5z^2-3r^2,
        #                      f5xz^2-xr^2, fzx^2-zy^2, fx^3-3xy^2
        return np.array([
            [0, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
        ], dtype=np.float64)
    else:
        raise ValueError(f"Unsupported angular momentum ll={ll}")


def build_basis_trans_index(elem_orb_map):
    """Build per-element basis transformation matrices from the orbital map.

    For each element, constructs a block-diagonal transformation matrix
    that converts the full set of orbitals from OpenMX ordering to the
    standard ordering.

    Parameters
    ----------
    elem_orb_map : dict
        Mapping from element symbol to a list of angular momentum quantum
        numbers. Example: ``{"Si": [0, 0, 1, 1, 2], "O": [0, 0, 1]}``.

    Returns
    -------
    dict
        Mapping from element symbol to the full transformation matrix
        (numpy.ndarray).
    """
    trans_map = {}
    for elem, l_list in elem_orb_map.items():
        blocks = []
        for ll in l_list:
            blocks.append(BASIS_TRANS_OPENMX2WIKI(ll))
        if blocks:
            trans_map[elem] = _block_diag(blocks)
        else:
            trans_map[elem] = np.eye(0)
    return trans_map


def _block_diag(matrices):
    """Construct a block-diagonal matrix from a list of square matrices.

    Parameters
    ----------
    matrices : list of numpy.ndarray
        List of square matrices.

    Returns
    -------
    numpy.ndarray
        Block-diagonal matrix.
    """
    sizes = [m.shape[0] for m in matrices]
    total = sum(sizes)
    result = np.zeros((total, total), dtype=np.float64)
    offset = 0
    for m, s in zip(matrices, sizes):
        result[offset:offset + s, offset:offset + s] = m
        offset += s
    return result


def apply_basis_transform(block, trans_idx1, trans_idx2, spinful):
    """Apply basis transformation to a Hamiltonian block.

    Transforms a Hamiltonian matrix block from the OpenMX basis ordering
    to the standard ordering using pre-computed transformation matrices.

    Parameters
    ----------
    block : numpy.ndarray
        The Hamiltonian block to transform.
    trans_idx1 : numpy.ndarray
        Transformation matrix for the first atom.
    trans_idx2 : numpy.ndarray
        Transformation matrix for the second atom.
    spinful : bool
        Whether the calculation is spin-polarized (SOC).

    Returns
    -------
    numpy.ndarray
        Transformed Hamiltonian block.
    """
    if spinful:
        # For spinful (SOC), the block has shape (2*n1, 2*n2)
        # Build the spinful transformation as a Kronecker product with 2x2 identity
        n1 = trans_idx1.shape[0]
        n2 = trans_idx2.shape[0]
        T1 = np.kron(np.eye(2), trans_idx1)
        T2 = np.kron(np.eye(2), trans_idx2)
        return T1 @ block @ T2.T
    else:
        return trans_idx1 @ block @ trans_idx2.T


# ---------------------------------------------------------------------------
# Orbital basis definitions
# ---------------------------------------------------------------------------

def _get_basis_def_14():
    """Return the orbital basis definition for nao_max=14.

    This corresponds to the smaller PAO basis set with s, p, d orbitals only.

    Returns
    -------
    dict
        Mapping from element symbol to orbital specification string.
    """
    basis = {
        "H":  "s1p1",
        "He": "s1p1",
        "Li": "s2p1",
        "Be": "s2p1",
        "B":  "s2p1d1",
        "C":  "s2p1d1",
        "N":  "s2p1d1",
        "O":  "s2p1d1",
        "F":  "s2p1d1",
        "Ne": "s2p1d1",
        "Na": "s3p2d1",
        "Mg": "s3p2d1",
        "Al": "s2p2d1",
        "Si": "s2p2d1",
        "P":  "s2p2d1",
        "S":  "s2p2d1",
        "Cl": "s2p2d1",
        "Ar": "s2p2d1",
        "K":  "s3p2d1",
        "Ca": "s3p2d1",
        "Sc": "s3p2d2",
        "Ti": "s3p2d2",
        "V":  "s3p2d2",
        "Cr": "s3p2d2",
        "Mn": "s3p2d2",
        "Fe": "s3p2d2",
        "Co": "s3p2d2",
        "Ni": "s3p2d2",
        "Cu": "s3p2d2",
        "Zn": "s3p2d2",
        "Ga": "s2p2d2",
        "Ge": "s2p2d2",
        "As": "s2p2d2",
        "Se": "s2p2d2",
        "Br": "s2p2d2",
        "Kr": "s2p2d2",
        "Rb": "s3p2d1",
        "Sr": "s3p2d1",
        "Y":  "s3p2d2",
        "Zr": "s3p2d2",
        "Nb": "s3p2d2",
        "Mo": "s3p2d2",
        "Tc": "s3p2d2",
        "Ru": "s3p2d2",
        "Rh": "s3p2d2",
        "Pd": "s3p2d2",
        "Ag": "s3p2d2",
        "Cd": "s3p2d2",
        "In": "s2p2d2",
        "Sn": "s2p2d2",
        "Sb": "s2p2d2",
        "Te": "s2p2d2",
        "I":  "s2p2d2",
        "Xe": "s2p2d2",
        "Cs": "s3p2d1",
        "Ba": "s3p2d1",
        "La": "s3p2d2",
        "Ce": "s3p2d2",
        "Hf": "s3p2d2",
        "Ta": "s3p2d2",
        "W":  "s3p2d2",
        "Re": "s3p2d2",
        "Os": "s3p2d2",
        "Ir": "s3p2d2",
        "Pt": "s3p2d2",
        "Au": "s3p2d2",
        "Hg": "s3p2d2",
        "Tl": "s2p2d2",
        "Pb": "s2p2d2",
        "Bi": "s2p2d2",
    }
    return basis


def _get_basis_def_19():
    """Return the orbital basis definition for nao_max=19.

    This corresponds to a medium-sized PAO basis set with s, p, d orbitals
    and some additional radial functions.

    Returns
    -------
    dict
        Mapping from element symbol to orbital specification string.
    """
    basis = {
        "H":  "s2p1",
        "He": "s2p1",
        "Li": "s3p2",
        "Be": "s3p2",
        "B":  "s2p2d1",
        "C":  "s2p2d1",
        "N":  "s2p2d1",
        "O":  "s2p2d1",
        "F":  "s2p2d1",
        "Ne": "s2p2d1",
        "Na": "s3p2d2",
        "Mg": "s3p2d2",
        "Al": "s3p2d1",
        "Si": "s3p2d1",
        "P":  "s3p2d1",
        "S":  "s3p2d1",
        "Cl": "s3p2d1",
        "Ar": "s3p2d1",
        "K":  "s3p2d2",
        "Ca": "s3p2d2",
        "Sc": "s3p2d2",
        "Ti": "s3p2d2",
        "V":  "s3p2d2",
        "Cr": "s3p2d2",
        "Mn": "s3p2d2",
        "Fe": "s3p2d2",
        "Co": "s3p2d2",
        "Ni": "s3p2d2",
        "Cu": "s3p2d2",
        "Zn": "s3p2d2",
        "Ga": "s3p2d2",
        "Ge": "s3p2d2",
        "As": "s3p2d2",
        "Se": "s3p2d2",
        "Br": "s3p2d2",
        "Kr": "s3p2d2",
        "Rb": "s3p2d2",
        "Sr": "s3p2d2",
        "Y":  "s3p2d2",
        "Zr": "s3p2d2",
        "Nb": "s3p2d2",
        "Mo": "s3p2d2",
        "Tc": "s3p2d2",
        "Ru": "s3p2d2",
        "Rh": "s3p2d2",
        "Pd": "s3p2d2",
        "Ag": "s3p2d2",
        "Cd": "s3p2d2",
        "In": "s3p2d2",
        "Sn": "s3p2d2",
        "Sb": "s3p2d2",
        "Te": "s3p2d2",
        "I":  "s3p2d2",
        "Xe": "s3p2d2",
        "Cs": "s3p2d2",
        "Ba": "s3p2d2",
        "La": "s3p2d2",
        "Ce": "s3p2d2",
        "Hf": "s3p2d2",
        "Ta": "s3p2d2",
        "W":  "s3p2d2",
        "Re": "s3p2d2",
        "Os": "s3p2d2",
        "Ir": "s3p2d2",
        "Pt": "s3p2d2",
        "Au": "s3p2d2",
        "Hg": "s3p2d2",
        "Tl": "s3p2d2",
        "Pb": "s3p2d2",
        "Bi": "s3p2d2",
    }
    return basis


def _get_basis_def_26():
    """Return the orbital basis definition for nao_max=26.

    This corresponds to the full PAO basis set including f orbitals,
    which is the default for the UniHam benchmark.

    Returns
    -------
    dict
        Mapping from element symbol to orbital specification string.
    """
    basis = {
        "H":  "s2p1",
        "He": "s2p1",
        "Li": "s3p2",
        "Be": "s3p2",
        "B":  "s2p2d1",
        "C":  "s2p2d1",
        "N":  "s2p2d1",
        "O":  "s2p2d1",
        "F":  "s2p2d1",
        "Ne": "s2p2d1",
        "Na": "s3p2d2",
        "Mg": "s3p2d2",
        "Al": "s3p2d1f1",
        "Si": "s3p2d1f1",
        "P":  "s3p2d1f1",
        "S":  "s3p2d1f1",
        "Cl": "s3p2d1f1",
        "Ar": "s3p2d1f1",
        "K":  "s3p2d2",
        "Ca": "s3p2d2",
        "Sc": "s3p2d2f1",
        "Ti": "s3p2d2f1",
        "V":  "s3p2d2f1",
        "Cr": "s3p2d2f1",
        "Mn": "s3p2d2f1",
        "Fe": "s3p2d2f1",
        "Co": "s3p2d2f1",
        "Ni": "s3p2d2f1",
        "Cu": "s3p2d2f1",
        "Zn": "s3p2d2f1",
        "Ga": "s3p2d2f1",
        "Ge": "s3p2d2f1",
        "As": "s3p2d2f1",
        "Se": "s3p2d2f1",
        "Br": "s3p2d2f1",
        "Kr": "s3p2d2f1",
        "Rb": "s3p2d2",
        "Sr": "s3p2d2",
        "Y":  "s3p2d2f1",
        "Zr": "s3p2d2f1",
        "Nb": "s3p2d2f1",
        "Mo": "s3p2d2f1",
        "Tc": "s3p2d2f1",
        "Ru": "s3p2d2f1",
        "Rh": "s3p2d2f1",
        "Pd": "s3p2d2f1",
        "Ag": "s3p2d2f1",
        "Cd": "s3p2d2f1",
        "In": "s3p2d2f1",
        "Sn": "s3p2d2f1",
        "Sb": "s3p2d2f1",
        "Te": "s3p2d2f1",
        "I":  "s3p2d2f1",
        "Xe": "s3p2d2f1",
        "Cs": "s3p2d2f1",
        "Ba": "s3p2d2f1",
        "La": "s3p2d2f1",
        "Ce": "s3p2d2f1",
        "Hf": "s3p2d2f1",
        "Ta": "s3p2d2f1",
        "W":  "s3p2d2f1",
        "Re": "s3p2d2f1",
        "Os": "s3p2d2f1",
        "Ir": "s3p2d2f1",
        "Pt": "s3p2d2f1",
        "Au": "s3p2d2f1",
        "Hg": "s3p2d2f1",
        "Tl": "s3p2d2f1",
        "Pb": "s3p2d2f1",
        "Bi": "s3p2d2f1",
    }
    return basis


def get_basis_def(nao_max):
    """Get the orbital basis definition for a given nao_max value.

    Parameters
    ----------
    nao_max : int
        Maximum number of atomic orbitals per atom. Must be 14, 19, or 26.

    Returns
    -------
    dict
        Mapping from element symbol to orbital specification string.

    Raises
    ------
    ValueError
        If nao_max is not one of the supported values.
    """
    if nao_max == 14:
        return _get_basis_def_14()
    elif nao_max == 19:
        return _get_basis_def_19()
    elif nao_max == 26:
        return _get_basis_def_26()
    else:
        raise ValueError(
            f"Unsupported nao_max={nao_max}. Must be 14, 19, or 26."
        )


# ---------------------------------------------------------------------------
# Orbital string parsing
# ---------------------------------------------------------------------------

def convert_orbital_string_to_list(s):
    """Convert an orbital specification string to a list of angular momentum
    quantum numbers.

    The string format is like ``"s2p2d1f1"`` meaning 2 s-orbitals, 2 p-orbitals,
    1 d-orbital, and 1 f-orbital. Each character (s/p/d/f) is followed by a
    digit indicating the number of that orbital type.

    Parameters
    ----------
    s : str
        Orbital specification string, e.g. ``"s2p2d1f1"``.

    Returns
    -------
    list of int
        List of angular momentum quantum numbers. For ``"s2p2d1f1"``,
        returns ``[0, 0, 1, 1, 2, 3]``.
    """
    orb_char_to_l = {"s": 0, "p": 1, "d": 2, "f": 3}
    l_list = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch in orb_char_to_l:
            ll = orb_char_to_l[ch]
            # Read the count digit(s)
            i += 1
            num_str = ""
            while i < len(s) and s[i].isdigit():
                num_str += s[i]
                i += 1
            count = int(num_str) if num_str else 1
            l_list.extend([ll] * count)
        else:
            i += 1
    return l_list


def get_orbital_count_from_l_list(l_list):
    """Compute the total number of orbitals from a list of angular momentum
    quantum numbers.

    Each angular momentum ``l`` contributes ``2*l + 1`` orbitals.

    Parameters
    ----------
    l_list : list of int
        List of angular momentum quantum numbers.

    Returns
    -------
    int
        Total orbital count.
    """
    return sum(2 * ll + 1 for ll in l_list)


# ---------------------------------------------------------------------------
# Binary/text file readers
# ---------------------------------------------------------------------------

class BinaryFileReader:
    """Reader for binary files produced by OpenMX (.scfout format).

    Provides convenience methods to read arrays of integers and doubles
    from a binary file, respecting the OpenMX storage convention.

    Parameters
    ----------
    filepath : str
        Path to the binary file.
    """

    def __init__(self, filepath):
        self.filepath = filepath
        self.f = open(filepath, "rb")

    def read_int(self, count=1):
        """Read ``count`` 32-bit integers.

        Parameters
        ----------
        count : int
            Number of integers to read.

        Returns
        -------
        int or list of int
            Single integer if count=1, else list of integers.
        """
        data = struct.unpack(f"<{count}i", self.f.read(4 * count))
        return data[0] if count == 1 else list(data)

    def read_double(self, count=1):
        """Read ``count`` 64-bit doubles.

        Parameters
        ----------
        count : int
            Number of doubles to read.

        Returns
        -------
        float or list of float
            Single float if count=1, else list of floats.
        """
        data = struct.unpack(f"<{count}d", self.f.read(8 * count))
        return data[0] if count == 1 else list(data)

    def read_int_array(self, shape):
        """Read an integer array of the given shape.

        Parameters
        ----------
        shape : tuple of int
            Shape of the output array.

        Returns
        -------
        numpy.ndarray
            Integer array of the specified shape.
        """
        count = 1
        for s in shape:
            count *= s
        data = self.read_int(count)
        if isinstance(data, int):
            data = [data]
        return np.array(data, dtype=np.int32).reshape(shape)

    def read_double_array(self, shape):
        """Read a double array of the given shape.

        Parameters
        ----------
        shape : tuple of int
            Shape of the output array.

        Returns
        -------
        numpy.ndarray
            Double array of the specified shape.
        """
        count = 1
        for s in shape:
            count *= s
        data = self.read_double(count)
        if isinstance(data, float):
            data = [data]
        return np.array(data, dtype=np.float64).reshape(shape)

    def skip(self, nbytes):
        """Skip forward by ``nbytes`` bytes.

        Parameters
        ----------
        nbytes : int
            Number of bytes to skip.
        """
        self.f.seek(nbytes, 1)

    def close(self):
        """Close the file."""
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class TextFileReader:
    """Simple text file reader that provides line-by-line access with
    type conversion.

    Parameters
    ----------
    filepath : str
        Path to the text file.
    """

    def __init__(self, filepath):
        self.filepath = filepath
        with open(filepath, "r") as f:
            self.lines = f.readlines()
        self.pos = 0

    def readline(self):
        """Read the next line.

        Returns
        -------
        str
            The next line, stripped of whitespace.
        """
        if self.pos >= len(self.lines):
            return ""
        line = self.lines[self.pos].strip()
        self.pos += 1
        return line

    def read_int(self):
        """Read a single integer from the next line.

        Returns
        -------
        int
        """
        return int(self.readline())

    def read_float(self):
        """Read a single float from the next line.

        Returns
        -------
        float
        """
        return float(self.readline())

    def read_ints(self):
        """Read a line of space-separated integers.

        Returns
        -------
        list of int
        """
        return [int(x) for x in self.readline().split()]

    def read_floats(self):
        """Read a line of space-separated floats.

        Returns
        -------
        list of float
        """
        return [float(x) for x in self.readline().split()]


# ---------------------------------------------------------------------------
# scfout reader
# ---------------------------------------------------------------------------

def read_scfout_structure(scfout_path):
    """Read structural and Hamiltonian information from an OpenMX .scfout file.

    Parses the binary .scfout file to extract lattice vectors, atomic
    positions, species information, orbital counts, neighbor lists, cell
    shifts, and Hamiltonian / overlap matrix elements.

    Parameters
    ----------
    scfout_path : str
        Path to the .scfout binary file.

    Returns
    -------
    dict
        Dictionary with keys:
        - ``atomnum``: number of atoms
        - ``Catomnum``, ``Latomnum``, ``Ratomnum``: constraint atoms
        - ``TCpyCell``: total copy cells
        - ``SpinP_switch``: spin polarization switch
        - ``Solver``: solver type
        - ``ChemP``: chemical potential (Hartree)
        - ``E_Temp``: electronic temperature
        - ``tv``: lattice vectors (3x3, Bohr)
        - ``rtv``: reciprocal lattice vectors (3x3)
        - ``Gxyz``: atomic positions (atomnum x 4, Bohr; col 0 is species index)
        - ``Total_NumOrbs``: list of total orbitals per atom
        - ``FNAN``: number of first neighbors per atom
        - ``natn``: neighbor atom indices (list of arrays)
        - ``ncn``: neighbor cell indices (list of arrays)
        - ``atv``: cell translation vectors
        - ``atv_ijk``: cell translation indices
        - ``Hks``: Hamiltonian matrices (spin, atom, neighbor, orb_i, orb_j)
        - ``OLP``: overlap matrices (atom, neighbor, orb_i, orb_j)
        - ``iHks``: imaginary Hamiltonian (if SOC)
    """
    reader = BinaryFileReader(scfout_path)

    # Read header integers
    # Note: scfout format starts with some version/size info
    # then atomnum, SpinP_switch, Catomnum, Latomnum, Ratomnum, TCpyCell
    # The exact format depends on the OpenMX version

    # Try to read the version marker
    buf_size = reader.read_int()  # record size or version

    atomnum = reader.read_int()
    SpinP_switch = reader.read_int()
    Catomnum = reader.read_int()
    Latomnum = reader.read_int()
    Ratomnum = reader.read_int()
    TCpyCell = reader.read_int()

    # Solver, ChemP, E_Temp
    Solver = reader.read_int()
    ChemP = reader.read_double()
    E_Temp = reader.read_double()

    info = {
        "atomnum": atomnum,
        "SpinP_switch": SpinP_switch,
        "Catomnum": Catomnum,
        "Latomnum": Latomnum,
        "Ratomnum": Ratomnum,
        "TCpyCell": TCpyCell,
        "Solver": Solver,
        "ChemP": ChemP,
        "E_Temp": E_Temp,
    }

    # order of PAO: Total_NumOrbs for each atom (1-indexed in OpenMX)
    Total_NumOrbs = []
    for _ in range(atomnum):
        Total_NumOrbs.append(reader.read_int())
    info["Total_NumOrbs"] = Total_NumOrbs

    # FNAN: number of first neighbors for each atom
    FNAN = []
    for _ in range(atomnum):
        FNAN.append(reader.read_int())
    info["FNAN"] = FNAN

    # natn and ncn: neighbor atom and cell indices
    natn = []
    ncn = []
    for ia in range(atomnum):
        n_neigh = FNAN[ia] + 1  # includes self
        natn_i = []
        ncn_i = []
        for _ in range(n_neigh):
            natn_i.append(reader.read_int())
        for _ in range(n_neigh):
            ncn_i.append(reader.read_int())
        natn.append(natn_i)
        ncn.append(ncn_i)
    info["natn"] = natn
    info["ncn"] = ncn

    # Cell translation vectors: atv[TCpyCell+1][4]
    atv = []
    for _ in range(TCpyCell + 1):
        vec = reader.read_double(4)
        atv.append(vec)
    atv = np.array(atv)
    info["atv"] = atv

    # Cell translation indices: atv_ijk[TCpyCell+1][4]
    atv_ijk = []
    for _ in range(TCpyCell + 1):
        ijk = reader.read_int(4)
        atv_ijk.append(ijk)
    atv_ijk = np.array(atv_ijk)
    info["atv_ijk"] = atv_ijk

    # Lattice vectors tv[4][4] (1-indexed)
    tv = np.zeros((3, 3))
    for i in range(3):
        vals = reader.read_double(3)
        tv[i] = vals
    info["tv"] = tv

    # Reciprocal lattice vectors rtv[4][4]
    rtv = np.zeros((3, 3))
    for i in range(3):
        vals = reader.read_double(3)
        rtv[i] = vals
    info["rtv"] = rtv

    # Atomic positions Gxyz[atomnum][4] (species, x, y, z in Bohr)
    Gxyz = np.zeros((atomnum, 4))
    for ia in range(atomnum):
        vals = reader.read_double(4)
        Gxyz[ia] = vals
    info["Gxyz"] = Gxyz

    # Hamiltonian Hks
    num_spin = SpinP_switch + 1 if SpinP_switch < 3 else 4
    Hks = []
    for ispin in range(num_spin):
        Hks_spin = []
        for ia in range(atomnum):
            n_neigh = FNAN[ia] + 1
            n_orb_i = Total_NumOrbs[ia]
            Hks_atom = []
            for jn in range(n_neigh):
                jatom = natn[ia][jn] - 1  # convert to 0-indexed
                n_orb_j = Total_NumOrbs[jatom]
                block = reader.read_double_array((n_orb_i, n_orb_j))
                Hks_atom.append(block)
            Hks_spin.append(Hks_atom)
        Hks.append(Hks_spin)
    info["Hks"] = Hks

    # Overlap OLP (only one spin channel)
    OLP = []
    for ia in range(atomnum):
        n_neigh = FNAN[ia] + 1
        n_orb_i = Total_NumOrbs[ia]
        OLP_atom = []
        for jn in range(n_neigh):
            jatom = natn[ia][jn] - 1
            n_orb_j = Total_NumOrbs[jatom]
            block = reader.read_double_array((n_orb_i, n_orb_j))
            OLP_atom.append(block)
        OLP.append(OLP_atom)
    info["OLP"] = OLP

    # If SOC (SpinP_switch == 3), read imaginary Hamiltonian
    if SpinP_switch == 3:
        iHks = []
        for ispin in range(3):  # 3 imaginary components
            iHks_spin = []
            for ia in range(atomnum):
                n_neigh = FNAN[ia] + 1
                n_orb_i = Total_NumOrbs[ia]
                iHks_atom = []
                for jn in range(n_neigh):
                    jatom = natn[ia][jn] - 1
                    n_orb_j = Total_NumOrbs[jatom]
                    block = reader.read_double_array((n_orb_i, n_orb_j))
                    iHks_atom.append(block)
                iHks_spin.append(iHks_atom)
            iHks.append(iHks_spin)
        info["iHks"] = iHks

    reader.close()
    return info


def read_openmx_out(out_path, atomnum):
    """Read element species information from an OpenMX .dat / .out file.

    Parses the input file to extract element symbols for each atom
    based on the species definitions and atom coordinate assignments.

    Parameters
    ----------
    out_path : str
        Path to the OpenMX .dat input file.
    atomnum : int
        Expected number of atoms.

    Returns
    -------
    dict
        Dictionary with key ``"elements"`` mapping to a list of element
        symbols (length ``atomnum``).
    """
    # Parse the Species.Number and Definition.of.Atomic.Species blocks
    # to build a mapping from species label to element symbol
    species_map = {}  # label -> element symbol
    elements = [None] * atomnum

    with open(out_path, "r") as f:
        lines = f.readlines()

    # Parse Definition.of.Atomic.Species block
    in_species_block = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("<Definition.of.Atomic.Species"):
            in_species_block = True
            continue
        if stripped.startswith("Definition.of.Atomic.Species>"):
            in_species_block = False
            continue
        if in_species_block and stripped:
            parts = stripped.split()
            if len(parts) >= 3:
                label = parts[0]  # e.g., "Si1"
                # The PAO spec contains the element: e.g., "Si7.0-s2p2d1"
                pao_spec = parts[1]
                # Extract element from PAO spec: everything before the first digit
                elem = ""
                for ch in pao_spec:
                    if ch.isalpha():
                        elem += ch
                    else:
                        break
                species_map[label] = elem

    # Parse Atoms.SpeciesAndCoordinates block
    in_atoms_block = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("<Atoms.SpeciesAndCoordinates"):
            in_atoms_block = True
            continue
        if stripped.startswith("Atoms.SpeciesAndCoordinates>"):
            in_atoms_block = False
            continue
        if in_atoms_block and stripped:
            parts = stripped.split()
            if len(parts) >= 2:
                try:
                    idx = int(parts[0]) - 1  # 1-indexed to 0-indexed
                    label = parts[1]
                    if 0 <= idx < atomnum:
                        # Try direct match first
                        if label in species_map:
                            elements[idx] = species_map[label]
                        else:
                            # The label might be the element symbol itself
                            elem = ""
                            for ch in label:
                                if ch.isalpha():
                                    elem += ch
                                else:
                                    break
                            elements[idx] = elem
                except (ValueError, IndexError):
                    continue

    return {"elements": elements}


# ---------------------------------------------------------------------------
# Atom pair ordering builders
# ---------------------------------------------------------------------------

def build_scfout_atom_pairs(scfout_info):
    """Build the atom pair list from scfout neighbor information.

    Generates a list of (atom_i, atom_j, cell_shift) tuples from the
    scfout neighbor list, representing all Hamiltonian matrix blocks.

    Parameters
    ----------
    scfout_info : dict
        Output of :func:`read_scfout_structure`.

    Returns
    -------
    list of tuple
        Each tuple is (i, j, (R1, R2, R3)) where i, j are 0-indexed
        atom indices and (R1, R2, R3) is the cell shift.
    """
    atomnum = scfout_info["atomnum"]
    natn = scfout_info["natn"]
    ncn = scfout_info["ncn"]
    FNAN = scfout_info["FNAN"]
    atv_ijk = scfout_info["atv_ijk"]

    atom_pairs = []
    for ia in range(atomnum):
        n_neigh = FNAN[ia] + 1
        for jn in range(n_neigh):
            ja = natn[ia][jn] - 1  # 0-indexed
            cell_idx = ncn[ia][jn]
            R = tuple(int(x) for x in atv_ijk[cell_idx][1:4])
            atom_pairs.append((ia, ja, R))

    return atom_pairs


def build_npy_order_from_scfout(scfout_info):
    """Build the NPY data ordering based on scfout atom pairs.

    The NPY file stores Hamiltonian blocks in the same order as the
    scfout neighbor list. This function returns that ordering.

    Parameters
    ----------
    scfout_info : dict
        Output of :func:`read_scfout_structure`.

    Returns
    -------
    list of tuple
        List of (atom_i, atom_j, cell_shift) tuples defining the NPY order.
    """
    return build_scfout_atom_pairs(scfout_info)


def build_npy_order(atomnum, edge_index, cell_shift):
    """Build the NPY data ordering from graph data.

    The NPY file from the model prediction stores Hamiltonian blocks
    in the order defined by the graph's edge list.

    Parameters
    ----------
    atomnum : int
        Number of atoms.
    edge_index : numpy.ndarray
        Edge index array of shape (2, num_edges), where edge_index[0]
        are source atoms and edge_index[1] are target atoms.
    cell_shift : numpy.ndarray
        Cell shift array of shape (num_edges, 3).

    Returns
    -------
    list of tuple
        List of (atom_i, atom_j, (R1, R2, R3)) tuples.
    """
    num_edges = edge_index.shape[1]
    npy_order = []
    for e in range(num_edges):
        i = int(edge_index[0, e])
        j = int(edge_index[1, e])
        R = tuple(int(x) for x in cell_shift[e])
        npy_order.append((i, j, R))
    return npy_order


def build_scfout_order(scfout_info):
    """Build the scfout ordering for Hamiltonian blocks.

    This is the same as :func:`build_scfout_atom_pairs` but is provided
    as a distinct function for clarity in the conversion pipeline.

    Parameters
    ----------
    scfout_info : dict
        Output of :func:`read_scfout_structure`.

    Returns
    -------
    list of tuple
        List of (atom_i, atom_j, cell_shift) tuples in scfout order.
    """
    return build_scfout_atom_pairs(scfout_info)


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def load_hs_json(hs_json_path):
    """Load the HS.json file from a DeepH reference directory.

    The HS.json file contains atom pair information including edge indices
    and cell shifts that define the Hamiltonian block ordering.

    Parameters
    ----------
    hs_json_path : str
        Path to the HS.json file.

    Returns
    -------
    dict
        Parsed JSON content. Expected keys include ``"edge_index"``,
        ``"cell_shift"``, ``"num_atoms"``, etc.
    """
    with open(hs_json_path, "r") as f:
        data = json.load(f)
    return data


def load_graph_data(graph_data_path):
    """Load graph data for a structure from a directory.

    The graph data directory contains files that define the graph structure
    used by the model, including edge indices and cell shifts.

    Parameters
    ----------
    graph_data_path : str
        Path to the graph data directory for a structure.

    Returns
    -------
    dict
        Dictionary with keys:
        - ``"edge_index"``: (2, num_edges) integer array
        - ``"cell_shift"``: (num_edges, 3) integer array
        - ``"num_atoms"``: int
        - ``"pos"``: (num_atoms, 3) float array (if available)
        - Additional keys depending on the data files present.
    """
    result = {}

    # Try loading from .npy files or .pt files
    edge_index_path = os.path.join(graph_data_path, "edge_index.npy")
    cell_shift_path = os.path.join(graph_data_path, "cell_shift.npy")
    pos_path = os.path.join(graph_data_path, "pos.npy")
    num_atoms_path = os.path.join(graph_data_path, "num_atoms.npy")

    if os.path.isfile(edge_index_path):
        result["edge_index"] = np.load(edge_index_path)
    if os.path.isfile(cell_shift_path):
        result["cell_shift"] = np.load(cell_shift_path)
    if os.path.isfile(pos_path):
        result["pos"] = np.load(pos_path)
    if os.path.isfile(num_atoms_path):
        result["num_atoms"] = int(np.load(num_atoms_path))

    # Also try loading from a single .npz file
    npz_path = os.path.join(graph_data_path, "graph_data.npz")
    if os.path.isfile(npz_path):
        npz = np.load(npz_path, allow_pickle=True)
        for key in npz.files:
            if key not in result:
                result[key] = npz[key]

    # Try loading from info.json for additional metadata
    info_json_path = os.path.join(graph_data_path, "info.json")
    if os.path.isfile(info_json_path):
        with open(info_json_path, "r") as f:
            info = json.load(f)
        for key, val in info.items():
            if key not in result:
                result[key] = val

    return result


# ---------------------------------------------------------------------------
# Main conversion: scfout mode
# ---------------------------------------------------------------------------

def convert_npy_to_h5(npy_path, scfout_info, elem_list, nao_max,
                      output_path, no_unit_convert=False):
    """Convert an NPY Hamiltonian file to DeepH H5 format using scfout info.

    Reads the flat NPY array, reshapes it according to the atom-pair ordering
    from the scfout neighbor list, applies basis transformations and unit
    conversion, and writes the result as an H5 file in DeepH format.

    Parameters
    ----------
    npy_path : str
        Path to the NPY file containing the Hamiltonian data.
    scfout_info : dict
        Output of :func:`read_scfout_structure`.
    elem_list : list of str
        Element symbol for each atom.
    nao_max : int
        Maximum number of atomic orbitals per atom.
    output_path : str
        Output H5 file path.
    no_unit_convert : bool
        If True, skip the Hartree-to-eV unit conversion.
    """
    # Load the NPY data
    npy_data = np.load(npy_path)
    print(f"  Loaded NPY: shape={npy_data.shape}, dtype={npy_data.dtype}")

    # Get basis definitions
    basis_def = get_basis_def(nao_max)

    # Build element -> orbital l_list map
    elem_orb_map = {}
    for elem in set(elem_list):
        if elem not in basis_def:
            raise ValueError(f"Element {elem} not found in basis definition for nao_max={nao_max}")
        orb_str = basis_def[elem]
        l_list = convert_orbital_string_to_list(orb_str)
        elem_orb_map[elem] = l_list

    # Build transformation matrices
    trans_map = build_basis_trans_index(elem_orb_map)

    # Determine if spinful
    spinful = scfout_info["SpinP_switch"] == 3

    # Build atom pairs from scfout
    atom_pairs = build_scfout_atom_pairs(scfout_info)
    atomnum = scfout_info["atomnum"]
    Total_NumOrbs = scfout_info["Total_NumOrbs"]

    # Unit conversion factor
    if no_unit_convert:
        conv_factor = 1.0
    else:
        conv_factor = HARTREE_TO_EV

    # Determine the expected block size
    # The NPY stores blocks sequentially; we need to split them up
    npy_idx = 0

    # Write H5 file
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    with h5py.File(output_path, "w") as h5f:
        for pair_idx, (ia, ja, R) in enumerate(atom_pairs):
            n_orb_i = Total_NumOrbs[ia]
            n_orb_j = Total_NumOrbs[ja]

            if spinful:
                block_size = (2 * n_orb_i) * (2 * n_orb_j)
            else:
                block_size = n_orb_i * n_orb_j

            # Extract the block from NPY data
            if npy_data.ndim == 1:
                block_flat = npy_data[npy_idx: npy_idx + block_size]
                npy_idx += block_size
            elif npy_data.ndim == 2:
                block_flat = npy_data[pair_idx]
            elif npy_data.ndim == 3:
                # Shape: (num_pairs, orb_i, orb_j) or (num_pairs, 2, block_size)
                block_flat = npy_data[pair_idx].flatten()
            else:
                block_flat = npy_data[pair_idx].flatten()

            # Handle complex data
            if block_flat.dtype in (np.complex64, np.complex128):
                if spinful:
                    block = block_flat.reshape(2 * n_orb_i, 2 * n_orb_j)
                else:
                    block = block_flat.reshape(n_orb_i, n_orb_j)
            else:
                # Real data - check if it has real+imag interleaved
                if block_flat.shape[0] == 2 * block_size:
                    real_part = block_flat[:block_size]
                    imag_part = block_flat[block_size:]
                    block_complex = real_part + 1j * imag_part
                    if spinful:
                        block = block_complex.reshape(2 * n_orb_i, 2 * n_orb_j)
                    else:
                        block = block_complex.reshape(n_orb_i, n_orb_j)
                else:
                    if spinful:
                        block = block_flat.reshape(2 * n_orb_i, 2 * n_orb_j)
                    else:
                        block = block_flat.reshape(n_orb_i, n_orb_j)
                    # Convert to complex (with zero imaginary part)
                    block = block.astype(np.complex128)

            # Apply unit conversion
            block = block * conv_factor

            # Apply basis transformation
            elem_i = elem_list[ia]
            elem_j = elem_list[ja]
            T_i = trans_map[elem_i]
            T_j = trans_map[elem_j]
            block = apply_basis_transform(block, T_i, T_j, spinful)

            # Build the H5 key: atom_i, atom_j, R1, R2, R3 (1-indexed atoms)
            key = f"{ia + 1}_{ja + 1}_{R[0]}_{R[1]}_{R[2]}"
            h5f.create_dataset(key, data=block)

    print(f"  Written H5: {output_path} ({len(atom_pairs)} blocks)")


# ---------------------------------------------------------------------------
# Conjugate pair mapping
# ---------------------------------------------------------------------------

def build_conjugate_pair_map(atom_pairs):
    """Build a mapping from each atom pair to its conjugate pair.

    For each pair (i, j, R), the conjugate is (j, i, -R). This is needed
    to enforce Hermitian symmetry of the Hamiltonian.

    Parameters
    ----------
    atom_pairs : list of tuple
        List of (atom_i, atom_j, (R1, R2, R3)) tuples.

    Returns
    -------
    dict
        Mapping from pair index to the index of its conjugate pair.
        If a conjugate is not found, the pair index maps to None.
    """
    # Build a lookup dictionary
    pair_to_idx = {}
    for idx, (i, j, R) in enumerate(atom_pairs):
        pair_to_idx[(i, j, R)] = idx

    conj_map = {}
    for idx, (i, j, R) in enumerate(atom_pairs):
        conj_R = tuple(-x for x in R)
        conj_key = (j, i, conj_R)
        conj_idx = pair_to_idx.get(conj_key, None)
        conj_map[idx] = conj_idx

    return conj_map


# ---------------------------------------------------------------------------
# Main conversion: DeepH reference mode
# ---------------------------------------------------------------------------

def convert_with_deeph_ref(npy_path, deeph_ref_dir, graph_data_path,
                           nao_max, output_path, no_unit_convert=False):
    """Convert an NPY Hamiltonian file to DeepH H5 format using a DeepH
    reference directory.

    This mode does not require OpenMX .scfout files. Instead, it uses the
    DeepH reference directory (which contains info.json and structure data)
    and the graph data directory (which contains edge_index and cell_shift)
    to determine the atom-pair ordering and basis information.

    Parameters
    ----------
    npy_path : str
        Path to the NPY file containing the Hamiltonian data.
    deeph_ref_dir : str
        Path to the DeepH reference directory for this structure.
        Expected to contain info.json (with element list, orbital info, etc.)
        and optionally HS.json.
    graph_data_path : str
        Path to the graph data directory for this structure.
        Expected to contain edge_index.npy and cell_shift.npy.
    nao_max : int
        Maximum number of atomic orbitals per atom.
    output_path : str
        Output H5 file path.
    no_unit_convert : bool
        If True, skip the Hartree-to-eV unit conversion. Predictions from
        neural networks are typically already in eV, so set this to True.
    """
    # Load graph data
    graph_data = load_graph_data(graph_data_path)

    if "edge_index" not in graph_data:
        raise FileNotFoundError(
            f"edge_index not found in graph data: {graph_data_path}"
        )
    if "cell_shift" not in graph_data:
        raise FileNotFoundError(
            f"cell_shift not found in graph data: {graph_data_path}"
        )

    edge_index = graph_data["edge_index"]
    cell_shift = graph_data["cell_shift"]

    # Ensure correct shapes
    if edge_index.ndim == 1:
        raise ValueError(f"edge_index has unexpected shape: {edge_index.shape}")
    if edge_index.shape[0] != 2:
        edge_index = edge_index.T  # Transpose if needed

    num_edges = edge_index.shape[1]

    # Load info.json from DeepH reference
    info_json_path = os.path.join(deeph_ref_dir, "info.json")
    if not os.path.isfile(info_json_path):
        raise FileNotFoundError(f"info.json not found: {info_json_path}")

    with open(info_json_path, "r") as f:
        info = json.load(f)

    # Extract element list and orbital information
    elem_list = info.get("elements", info.get("element", []))
    if isinstance(elem_list, dict):
        # Sometimes stored as {index: element}
        atomnum = max(int(k) for k in elem_list.keys()) + 1
        elem_list_ordered = [""] * atomnum
        for k, v in elem_list.items():
            elem_list_ordered[int(k)] = v
        elem_list = elem_list_ordered
    atomnum = len(elem_list)

    # Determine spinful from info
    spinful = info.get("spinful", False)
    if isinstance(spinful, str):
        spinful = spinful.lower() in ("true", "1", "yes")

    # Get basis definitions
    basis_def = get_basis_def(nao_max)

    # Build element -> orbital l_list map
    elem_orb_map = {}
    for elem in set(elem_list):
        if elem not in basis_def:
            raise ValueError(
                f"Element {elem} not found in basis definition for nao_max={nao_max}"
            )
        orb_str = basis_def[elem]
        l_list = convert_orbital_string_to_list(orb_str)
        elem_orb_map[elem] = l_list

    # Build transformation matrices
    trans_map = build_basis_trans_index(elem_orb_map)

    # Compute orbital count per atom
    orb_per_atom = []
    for elem in elem_list:
        l_list = elem_orb_map[elem]
        n_orb = get_orbital_count_from_l_list(l_list)
        orb_per_atom.append(n_orb)

    # Build NPY order from graph data
    npy_order = build_npy_order(atomnum, edge_index, cell_shift)

    # Load the NPY data
    npy_data = np.load(npy_path, allow_pickle=True)
    print(f"  Loaded NPY: shape={npy_data.shape}, dtype={npy_data.dtype}")

    # Unit conversion factor
    # NOTE: predictions from neural networks are typically in eV already
    if no_unit_convert:
        conv_factor = 1.0
    else:
        conv_factor = HARTREE_TO_EV

    # Process blocks and write H5
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    with h5py.File(output_path, "w") as h5f:
        for pair_idx, (ia, ja, R) in enumerate(npy_order):
            n_orb_i = orb_per_atom[ia]
            n_orb_j = orb_per_atom[ja]

            if spinful:
                expected_shape = (2 * n_orb_i, 2 * n_orb_j)
            else:
                expected_shape = (n_orb_i, n_orb_j)

            # Extract block from NPY data
            if npy_data.ndim == 1:
                # Flat concatenation: need cumulative offset
                raise NotImplementedError(
                    "Flat NPY format not supported in DeepH-ref mode. "
                    "Use 2D or 3D NPY."
                )
            elif npy_data.ndim == 2:
                # Shape: (num_edges, block_size) or (num_edges, 2*block_size)
                block_flat = npy_data[pair_idx]
            elif npy_data.ndim == 3:
                # Shape: (num_edges, n_orb_i, n_orb_j) or similar
                block_flat = npy_data[pair_idx].flatten()
            else:
                block_flat = npy_data[pair_idx].flatten()

            # Determine block_size
            total_orb = expected_shape[0] * expected_shape[1]

            # Handle complex vs real data
            if block_flat.dtype in (np.complex64, np.complex128):
                block = block_flat[:total_orb].reshape(expected_shape)
            else:
                if block_flat.shape[0] == 2 * total_orb:
                    # Real + imaginary interleaved
                    real_part = block_flat[:total_orb]
                    imag_part = block_flat[total_orb:]
                    block = (real_part + 1j * imag_part).reshape(expected_shape)
                elif block_flat.shape[0] == total_orb:
                    block = block_flat.reshape(expected_shape).astype(np.complex128)
                else:
                    # Try to reshape as-is
                    block = block_flat.reshape(expected_shape).astype(np.complex128)

            # Apply unit conversion
            block = block * conv_factor

            # Apply basis transformation
            elem_i = elem_list[ia]
            elem_j = elem_list[ja]
            T_i = trans_map[elem_i]
            T_j = trans_map[elem_j]
            block = apply_basis_transform(block, T_i, T_j, spinful)

            # Build H5 key: atom_i, atom_j, R1, R2, R3 (1-indexed atoms)
            key = f"{ia + 1}_{ja + 1}_{R[0]}_{R[1]}_{R[2]}"

            # If this key already exists (e.g., duplicate pairs), sum them
            if key in h5f:
                existing = h5f[key][()]
                del h5f[key]
                h5f.create_dataset(key, data=existing + block)
            else:
                h5f.create_dataset(key, data=block)

    print(f"  Written H5: {output_path} ({len(npy_order)} blocks)")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Convert NPY Hamiltonian file to DeepH H5 format. "
                    "Supports two modes: (1) scfout mode using OpenMX output, "
                    "or (2) DeepH-ref mode using an existing DeepH reference."
    )

    # Required argument
    parser.add_argument(
        "--npy", required=True,
        help="Path to the input NPY file containing Hamiltonian data."
    )

    # scfout mode arguments
    parser.add_argument(
        "--scfout",
        help="Path to the OpenMX .scfout binary file (scfout mode)."
    )
    parser.add_argument(
        "--openmx-dat",
        help="Path to the OpenMX .dat input file for element info (scfout mode)."
    )

    # DeepH-ref mode arguments
    parser.add_argument(
        "--deeph-ref",
        help="Path to the DeepH reference directory (DeepH-ref mode)."
    )
    parser.add_argument(
        "--hs-json",
        help="Path to HS.json file. If not provided, will be read from "
             "the DeepH reference directory."
    )
    parser.add_argument(
        "--graph-data",
        help="Path to the graph data directory (DeepH-ref mode)."
    )

    # Common arguments
    parser.add_argument(
        "--nao-max", type=int, default=26,
        help="Maximum number of atomic orbitals per atom (default: 26). "
             "Supported values: 14, 19, 26."
    )
    parser.add_argument(
        "--output", default="hamiltonian.h5",
        help="Output H5 file path (default: hamiltonian.h5)."
    )
    parser.add_argument(
        "--no-unit-convert", action="store_true",
        help="Skip Hartree-to-eV unit conversion. Use this for model "
             "predictions that are already in eV."
    )

    args = parser.parse_args()

    # Validate arguments and determine mode
    if args.scfout and args.openmx_dat:
        # scfout mode
        print("Mode: scfout (using OpenMX .scfout + .dat files)")
        print(f"  NPY:        {args.npy}")
        print(f"  scfout:     {args.scfout}")
        print(f"  OpenMX dat: {args.openmx_dat}")
        print(f"  nao_max:    {args.nao_max}")
        print(f"  output:     {args.output}")
        print(f"  unit conv:  {'no' if args.no_unit_convert else 'yes (Hartree->eV)'}")

        # Read scfout
        scfout_info = read_scfout_structure(args.scfout)

        # Read element info
        openmx_info = read_openmx_out(args.openmx_dat, scfout_info["atomnum"])
        elem_list = openmx_info["elements"]

        # Validate element list
        if None in elem_list:
            missing = [i for i, e in enumerate(elem_list) if e is None]
            print(f"WARNING: Could not determine elements for atoms: {missing}",
                  file=sys.stderr)
            sys.exit(1)

        # Convert
        convert_npy_to_h5(
            npy_path=args.npy,
            scfout_info=scfout_info,
            elem_list=elem_list,
            nao_max=args.nao_max,
            output_path=args.output,
            no_unit_convert=args.no_unit_convert,
        )

    elif args.deeph_ref and args.graph_data:
        # DeepH-ref mode
        print("Mode: DeepH-ref (using reference directory + graph data)")
        print(f"  NPY:        {args.npy}")
        print(f"  DeepH ref:  {args.deeph_ref}")
        print(f"  Graph data: {args.graph_data}")
        print(f"  nao_max:    {args.nao_max}")
        print(f"  output:     {args.output}")
        print(f"  unit conv:  {'no' if args.no_unit_convert else 'yes (Hartree->eV)'}")

        convert_with_deeph_ref(
            npy_path=args.npy,
            deeph_ref_dir=args.deeph_ref,
            graph_data_path=args.graph_data,
            nao_max=args.nao_max,
            output_path=args.output,
            no_unit_convert=args.no_unit_convert,
        )

    else:
        print("ERROR: Must specify either (--scfout + --openmx-dat) for scfout mode, "
              "or (--deeph-ref + --graph-data) for DeepH-ref mode.",
              file=sys.stderr)
        parser.print_help()
        sys.exit(1)

    print("Done.")


if __name__ == "__main__":
    main()
