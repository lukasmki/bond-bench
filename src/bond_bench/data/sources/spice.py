"""SPICE 2.0.1 (doi:10.1038/s41597-022-01882-6; Zenodo 10975225, CC0).

One HDF5 group per molecule holds a mapped SMILES (``[C:1]...`` with explicit
H; map number k is atom k − 1 of ``atomic_numbers``), the subset name and
``conformations`` (Bohr) with ωB97M-D3BJ/def2-TZVPPD energies and gradients
(Hartree, Hartree/Bohr). Conformers come from MD sampling, some partially
optimized, so the lowest-energy conformer is the one closest to a minimum.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import h5py
import numpy as np
from rdkit import Chem

URL = "https://zenodo.org/api/records/10975225/files/SPICE-2.0.1.hdf5/content"
MD5 = "bfba2224b6540e1390a579569b475510"
FILENAME = "SPICE-2.0.1.hdf5"
BOHR_TO_ANGSTROM = 0.529177210903


def _text(dataset) -> str:
    value = dataset[()]
    value = value[0] if isinstance(value, np.ndarray) else value
    return value.decode() if isinstance(value, bytes) else str(value)


def mapped_mol(smiles: str) -> Chem.Mol | None:
    """Molecule from a mapped SMILES, atoms reordered by map number (0-based)."""
    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles(smiles, params)
    if mol is None:
        return None
    maps = [a.GetAtomMapNum() for a in mol.GetAtoms()]
    if sorted(maps) != list(range(1, len(maps) + 1)):
        return None
    order = [0] * len(maps)
    for idx, m in enumerate(maps):
        order[m - 1] = idx
    mol = Chem.RenumberAtoms(mol, order)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return mol


def iter_molecules(path: Path) -> Iterator[dict]:
    """Per molecule: name, subset, mapped SMILES and atomic numbers (no coordinates)."""
    with h5py.File(path, "r") as f:
        for name in f:
            g = f[name]
            yield {
                "name": name,
                "subset": _text(g["subset"]),
                "smiles": _text(g["smiles"]),
                "atomic_numbers": g["atomic_numbers"][()].astype(np.int64),
            }


def lowest_energy_conformer(path: Path, name: str) -> dict:
    """Positions (Å), DFT energy and gradient RMS (Hartree/Bohr) of the lowest-energy conformer."""
    with h5py.File(path, "r") as f:
        g = f[name]
        energy = g["dft_total_energy"][()]
        k = int(np.argmin(energy))
        grad = g["dft_total_gradient"][k]
        return {
            "positions": g["conformations"][k].astype(np.float64) * BOHR_TO_ANGSTROM,
            "energy": float(energy[k]),
            "gradient_rms": float(np.sqrt(np.mean(grad.astype(np.float64) ** 2))),
            "conformer": k,
            "n_conformers": len(energy),
        }
