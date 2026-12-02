"""tmQMg transition-metal complexes (doi:10.1039/D2DD00129B) with three-source SMILES.

Geometries come from ``uiocompcat/tmQMg`` (``tmQMg_xyz.zip``: DFT-optimized
mononuclear complexes from the CSD, MIT). SMILES come from Rasmussen et al.
(2025, doi:10.1186/s13321-025-01008-1), ``jensengroup/xyz2mol_tm`` (MIT):

- ``smiles_NBO_DFT_xyz``: ligand charges and connectivity from DFT-NBO;
- ``smiles_CSD_fix``: the CSD SMILES, repaired to be RDKit-parsable;
- ``smiles_huckel_DFT_xyz``: xyz2mol with extended-Hückel ligand charges on
  the tmQMg geometry (``smiles_huckel_CSD_xyz`` uses the CSD geometry instead).

Metal–ligand bonds are dative bonds from the ligand donor to the metal, and
the metal's formal charge is its oxidation state.
"""

from __future__ import annotations

import csv
import zipfile
from pathlib import Path

import numpy as np
from rdkit import Chem

XYZ2MOL_TM_COMMIT = "db2734b084045ef895528c7a3d5040d38da23983"
TMQMG_COMMIT = "e1dc9887b8f20a217a1db6ca972d726bcbaab45b"
SMILES_URL = f"https://raw.githubusercontent.com/jensengroup/xyz2mol_tm/{XYZ2MOL_TM_COMMIT}/SMILES_csvs/tmqmg_smiles.csv"
XYZ_URL = f"https://raw.githubusercontent.com/uiocompcat/tmQMg/{TMQMG_COMMIT}/data/tmQMg_xyz.zip"

#: The three independent label sources compared by Rasmussen et al.
SOURCES = ("smiles_NBO_DFT_xyz", "smiles_CSD_fix", "smiles_huckel_DFT_xyz")

_PT = Chem.GetPeriodicTable()


def canonical(smiles: str) -> str | None:
    """Stereo-free canonical SMILES, or None if RDKit cannot parse it."""
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def load_smiles(path: Path) -> list[dict]:
    """Rows of the SMILES table with canonical forms per source."""
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append({
                "id": row["IDs"],
                "charge": int(float(row["charge"])) if row["charge"] else None,
                "raw": {k: row[k] for k in SOURCES},
                "canonical": {k: canonical(row[k]) for k in SOURCES},
            })
    return rows


def read_xyz(archive: zipfile.ZipFile, csd_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Atomic numbers and positions (Å) of one complex."""
    lines = archive.read(f"xyz/{csd_id}.xyz").decode().splitlines()
    n = int(lines[0].split()[0])
    z, xyz = [], []
    for line in lines[2:2 + n]:
        sym, x, y, w = line.split()[:4]
        z.append(_PT.GetAtomicNumber(sym))
        xyz.append((float(x), float(y), float(w)))
    return np.array(z, dtype=np.int64), np.array(xyz, dtype=np.float64)
