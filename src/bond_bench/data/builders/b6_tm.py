"""B6: transition-metal complexes from tmQMg, labeled by three-source SMILES agreement.

Rasmussen et al. (2025) derived SMILES for tmQMg three independent ways
(DFT-NBO, repaired CSD SMILES, extended-Hückel xyz2mol). Complexes where all
three agree (stereo-free canonical SMILES) form the ``core`` tier. Complexes
where at least two parsable sources disagree form the ``ambiguous`` tier: the label is the
majority SMILES (else the CSD one), and every source SMILES is stored in
``meta.accept_smiles`` for the ``accept_match`` metric.

Labels follow the source convention: metal–ligand bonds are coordination
bonds (order 9, stored donor → metal), the metal's formal charge is its
oxidation state, and ligand charges are explicit. Carbene donors drawn ``[C]``
keep their pair as a lone pair (r = 0): the complexes are closed-shell
singlets. The label is mapped onto
the DFT geometry by a substructure match against the geometric graph:
ligand–ligand bonds must agree exactly with distance-based connectivity, and
every labeled donor must lie within r_M + r_D + ``ml_slack`` of the metal.
"""

from __future__ import annotations

import json
import logging
import zipfile
from collections import Counter

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

from ..chem import LabelError, identifiers, mol_to_record
from ..download import fetch
from ..sampling import derive_seed, stratified_sample
from ...eval.core.elements import METAL_CHARGES
from ..schema import METALS, MoleculeRecord
from ..sources import tmqmg
from .base import StratumBuilder

log = logging.getLogger(__name__)

_PT = Chem.GetPeriodicTable()
_ROW = {4: "3d", 5: "4d", 6: "5d"}


def _period(z: int) -> int:
    for p, last in enumerate((2, 10, 18, 36, 54, 86, 118), start=1):
        if z <= last:
            return p
    raise ValueError(z)


def geometric_graph(z: np.ndarray, positions: np.ndarray, ml_slack: float) -> Chem.RWMol:
    """Ligand bonds by distance (RDKit DetermineConnectivity) plus metal contacts within the window."""
    metal = np.isin(z, list(METALS))
    lig = np.flatnonzero(~metal)
    probe = Chem.RWMol()
    for k in lig:
        probe.AddAtom(Chem.Atom(int(z[k])))
    conf = Chem.Conformer(len(lig))
    for t, k in enumerate(lig):
        conf.SetAtomPosition(t, positions[k].tolist())
    probe.AddConformer(conf, assignId=True)
    rdDetermineBonds.DetermineConnectivity(probe)

    target = Chem.RWMol()
    for zi in z:
        atom = Chem.Atom(int(zi))
        atom.SetNoImplicit(True)
        target.AddAtom(atom)
    for b in probe.GetBonds():
        target.AddBond(int(lig[b.GetBeginAtomIdx()]), int(lig[b.GetEndAtomIdx()]), Chem.BondType.SINGLE)
    for m in np.flatnonzero(metal):
        r_m = _PT.GetRcovalent(int(z[m]))
        d = np.linalg.norm(positions - positions[m], axis=1)
        for k in lig:
            if d[k] <= r_m + _PT.GetRcovalent(int(z[k])) + ml_slack:
                target.AddBond(int(k), int(m), Chem.BondType.SINGLE)
    return target


def map_label(smiles: str, z: np.ndarray, positions: np.ndarray, ml_slack: float) -> Chem.Mol:
    """The labeled molecule with atoms in geometry order and the geometry as conformer."""
    ref = Chem.MolFromSmiles(smiles)
    if ref is None:
        raise LabelError("SMILES does not parse")
    ref = Chem.AddHs(ref)
    Chem.RemoveStereochemistry(ref)
    if sorted(a.GetAtomicNum() for a in ref.GetAtoms()) != sorted(z.tolist()):
        raise LabelError("composition differs from geometry")
    pattern = Chem.RWMol(ref)
    for atom in pattern.GetAtoms():
        atom.SetFormalCharge(0)
        atom.SetIsAromatic(False)
        atom.SetNumRadicalElectrons(0)
    for bond in pattern.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
    pattern.UpdatePropertyCache(strict=False)
    target = geometric_graph(z, positions, ml_slack)
    target.UpdatePropertyCache(strict=False)
    match = target.GetSubstructMatch(pattern, useChirality=False)
    if len(match) != len(z):
        raise LabelError("label does not map onto geometry")
    metal = np.isin(z, list(METALS))
    lig_bonds = lambda m, idx: sum(  # noqa: E731
        1 for b in m.GetBonds() if not (metal[idx(b.GetBeginAtomIdx())] or metal[idx(b.GetEndAtomIdx())])
    )
    if lig_bonds(target, lambda i: i) != lig_bonds(pattern, lambda p: match[p]):
        raise LabelError("extra ligand bonds in geometry")
    order = [0] * len(z)  # new atom t (geometry index) <- pattern atom p
    for p, t in enumerate(match):
        order[t] = p
    mol = Chem.RenumberAtoms(ref, order)
    conf = Chem.Conformer(mol.GetNumAtoms())
    conf.Set3D(True)
    for k, xyz in enumerate(positions):
        conf.SetAtomPosition(k, xyz.tolist())
    mol.RemoveAllConformers()
    mol.AddConformer(conf, assignId=True)
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:  # noqa: BLE001
        raise LabelError(f"sanitization failed: {exc}") from None
    return mol


def pair_donor_electrons(mol: Chem.Mol) -> bool:
    """Pair the 'radical' electrons RDKit gives carbene-like donors; False if any stay unpaired.

    tmQMg complexes are closed-shell singlets, so a ``[C]->M`` donor carries a
    lone pair. Modifies ``mol`` in place.
    """
    for bond in mol.GetBonds():
        if bond.GetBondType() == Chem.BondType.DATIVE:
            donor = bond.GetBeginAtom()
            if donor.GetNumRadicalElectrons() % 2 == 0:
                donor.SetNumRadicalElectrons(0)
    return not any(a.GetNumRadicalElectrons() for a in mol.GetAtoms())


class B6Builder(StratumBuilder):
    stratum_id = "B6"
    source_name = "tmqmg"
    defaults = {
        "ambiguous_fraction": 0.15,
        "ml_slack": 0.6,  # Å beyond r_M + r_D for a labeled coordination bond
        "max_atoms": 150,
        "oversample": 1.3,
    }

    def fetch(self) -> None:
        fetch(tmqmg.SMILES_URL, self.raw_dir / "tmqmg_smiles.csv")
        fetch(tmqmg.XYZ_URL, self.raw_dir / "tmQMg_xyz.zip")
        self.extra_attrs["source_commits"] = {
            "xyz2mol_tm": tmqmg.XYZ2MOL_TM_COMMIT, "tmQMg": tmqmg.TMQMG_COMMIT,
        }

    def _candidates(self, archive: zipfile.ZipFile) -> list[dict]:
        names = {n.split("/")[-1].removesuffix(".xyz") for n in archive.namelist() if n.endswith(".xyz")}
        out = []
        for row in tmqmg.load_smiles(self.raw_dir / "tmqmg_smiles.csv"):
            self.funnel["smiles_rows"] += 1
            if row["id"] not in names:
                self.reject("no tmQMg geometry")
                continue
            if row["charge"] is None:
                self.reject("no charge")
                continue
            parsed = {k: row["canonical"][k] for k in tmqmg.SOURCES if row["canonical"][k] is not None}
            if len(parsed) < 2:
                self.reject("fewer than two source SMILES")
                continue
            counts = Counter(parsed.values())
            top, votes = counts.most_common(1)[0]
            if votes == len(parsed) < 3:
                self.reject("unconfirmed: a source is missing, the others agree")
                continue
            tier = "core" if votes == 3 else "ambiguous"
            # majority form; without a majority, the repaired CSD SMILES (else NBO)
            pick = next(k for k in ("smiles_CSD_fix", "smiles_NBO_DFT_xyz", "smiles_huckel_DFT_xyz")
                        if k in parsed and (votes == 1 or parsed[k] == top))
            label = row["raw"][pick]
            metal_z = [a.GetAtomicNum() for a in Chem.MolFromSmiles(label).GetAtoms() if a.GetAtomicNum() in METALS]
            if len(metal_z) != 1:
                self.reject("not mononuclear")
                continue
            out.append({
                "id": row["id"], "charge": row["charge"], "tier": tier, "label": label,
                "alternatives": sorted({row["raw"][k] for k in parsed}),
                "metal": _PT.GetElementSymbol(metal_z[0]), "row": _ROW.get(_period(metal_z[0]), "other"),
            })
        self.funnel.update(Counter(f"candidates_{c['tier']}" for c in out))
        return out

    def _record(self, archive: zipfile.ZipFile, cand: dict) -> MoleculeRecord | None:
        z, positions = tmqmg.read_xyz(archive, cand["id"])
        if len(z) > self.params["max_atoms"]:
            self.reject("too many atoms")
            return None
        try:
            mol = map_label(cand["label"], z, positions, self.params["ml_slack"])
        except LabelError as exc:
            self.reject(f"map: {exc}")
            return None
        if Chem.GetFormalCharge(mol) != cand["charge"]:
            self.reject("label charge differs from tmQMg charge")
            return None
        if not pair_donor_electrons(mol):
            self.reject("unpaired electrons in a closed-shell label")
            return None
        metal = [a for a in mol.GetAtoms() if a.GetAtomicNum() in METALS][0]
        if metal.GetFormalCharge() not in METAL_CHARGES:
            self.reject("metal oxidation state out of range")
            return None
        donors = {b.GetOtherAtomIdx(metal.GetIdx()) for b in metal.GetBonds()}
        hapto = any(mol.GetBondBetweenAtoms(i, j) for i in donors for j in donors if i < j)
        lig = Chem.RWMol(mol)
        for idx in sorted((a.GetIdx() for a in lig.GetAtoms() if a.GetAtomicNum() in METALS), reverse=True):
            lig.RemoveAtom(idx)
        meta = {
            "source": "tmQMg", "csd_id": cand["id"], "metal": cand["metal"], "metal_row": cand["row"],
            "label_tier": cand["tier"], "n_ligands": len(Chem.GetMolFrags(lig)), "hapto": bool(hapto),
        }
        if cand["tier"] == "ambiguous":
            meta["accept_smiles"] = json.dumps(self._accepted(cand, z, positions))
        record = mol_to_record(mol, f"B6-{cand['id']}", cand["id"], meta)
        return record if self.accept(record) else None

    def _accepted(self, cand: dict, z: np.ndarray, positions: np.ndarray) -> list[str]:
        """Every source SMILES in the harness's canonical form (mapped onto the geometry where possible)."""
        out = set()
        for smi in cand["alternatives"]:
            try:
                out.add(identifiers(map_label(smi, z, positions, self.params["ml_slack"]))[0])
            except LabelError:
                form = tmqmg.canonical(smi)
                if form:
                    out.add(form)
        return sorted(out)

    def records(self) -> list[MoleculeRecord]:
        archive = zipfile.ZipFile(self.raw_dir / "tmQMg_xyz.zip")
        cands = self._candidates(archive)
        n_amb = round(self.n * self.params["ambiguous_fraction"])
        quotas = {"core": self.n - n_amb, "ambiguous": n_amb}
        key = lambda r: r.structure_id  # noqa: E731
        out: list[MoleculeRecord] = []
        for tier, n_tier in quotas.items():
            pool = [c for c in cands if c["tier"] == tier]
            strat = (lambda c: (c["metal"], c["charge"])) if tier == "core" else (lambda c: (c["row"], c["charge"]))
            picked = stratified_sample(
                pool, int(n_tier * self.params["oversample"]) + 1, derive_seed(self.seed, "B6", tier),
                strat, lambda c: c["id"],
            )
            recs = [r for c in picked if (r := self._record(archive, c)) is not None]
            self.funnel[f"mapped_{tier}"] = len(recs)
            out += stratified_sample(
                recs, n_tier, derive_seed(self.seed, "B6", tier, "final"),
                lambda r: (r.meta["metal"], r.total_charge) if tier == "core" else (r.meta["metal_row"], r.total_charge),
                key,
            )
        return sorted(out, key=key)
