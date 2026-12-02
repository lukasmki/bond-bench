"""B4: charged, zwitterionic and ionic species, labeled by the source graph.

Two sources, both with the source SMILES as label:

- **SPICE 2.0.1**: molecules with at least one formally charged atom (net
  ions and net-neutral charge-separated molecules alike), main-group
  elements only. Single molecules and ion pairs of charged fragments are
  taken whole; from clusters with neutral partners (amino acid–ligand pairs,
  dimers, solvated sets) the charged fragments are taken. One structure per
  heavy-atom graph. SPICE conformers are MD snapshots, so the lowest-energy
  one is relaxed with GFN2-xTB in ALPB water (implicit solvent keeps
  zwitterions from proton-transferring) and kept only if its connectivity is
  unchanged.
- **QCML**: closed-shell charged or charge-separated equilibrium structures
  (GFN0-xTB optimized, ≤ 8 heavy atoms) from shards B3 does not read, and not
  already in B3. They are small and supply most ylides and N-oxides.

Each record is tagged with its charge motifs (``meta.motifs``, "|"-joined).
Selection meets the manifest's minimum count per motif where the sources
allow; shortfalls are written to the build report.
"""

from __future__ import annotations

import hashlib
import logging
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from rdkit import Chem
from rdkit.Geometry import Point3D

from ...eval.core.elements import SUPPORTED_ELEMENTS
from ..chem import LabelError, mol_to_record
from ..download import fetch
from ..relax import same_connectivity, xtb_relax
from ..sampling import derive_seed, quota_sample
from ..schema import MoleculeRecord
from ..sources import qcml, spice
from ..store import StratumReader
from .base import StratumBuilder
from .qcml_common import qcml_record

log = logging.getLogger(__name__)

#: Charge motifs (SMARTS) tagged on every label; zwitterion is computed separately.
MOTIF_SMARTS = {
    "nitro": "[N+](=O)[O-]",
    "n_oxide": "[#7+;!$([#7+](=O)[O-])]-[O-]",
    "carboxylate": "[CX3](=O)[O-]",
    "ammonium": "[NX4+;!$([NX4+]-[O-])]",
    "ylide": "[#6-]-[#7+,#15+,#16+]",
}
_PATTERNS = {k: Chem.MolFromSmarts(v) for k, v in MOTIF_SMARTS.items()}
MOTIFS = (*MOTIF_SMARTS, "zwitterion")


def motifs(mol: Chem.Mol) -> frozenset[str]:
    """Charge motifs of a labeled molecule, plus ``cation``/``anion`` for a net charge."""
    out = {name for name, patt in _PATTERNS.items() if mol.HasSubstructMatch(patt)}
    pos = [a.GetIdx() for a in mol.GetAtoms() if a.GetFormalCharge() > 0]
    neg = [a.GetIdx() for a in mol.GetAtoms() if a.GetFormalCharge() < 0]
    q = Chem.GetFormalCharge(mol)
    # net neutral with separated (non-adjacent) charges in one molecule
    frag = {i: f for f, atoms in enumerate(Chem.GetMolFrags(mol)) for i in atoms}
    if q == 0 and any(
        frag[p] == frag[n] and mol.GetBondBetweenAtoms(p, n) is None for p in pos for n in neg
    ):
        out.add("zwitterion")
    if q > 0:
        out.add("cation")
    elif q < 0:
        out.add("anion")
    return frozenset(out)


def _charged(mol: Chem.Mol) -> bool:
    return any(a.GetFormalCharge() for a in mol.GetAtoms())


def _sub(mol: Chem.Mol, atoms) -> Chem.Mol:
    """The fragment on ``atoms`` (sorted), keeping charges, explicit H and conformers."""
    atoms = sorted(atoms)
    if len(atoms) == mol.GetNumAtoms():
        return Chem.Mol(mol)
    rw = Chem.RWMol(mol)
    for idx in sorted(set(range(mol.GetNumAtoms())) - set(atoms), reverse=True):
        rw.RemoveAtom(idx)
    sub = rw.GetMol()
    Chem.SanitizeMol(sub)
    return sub


def _relax_one(task: tuple[str, str, str]) -> tuple[str, np.ndarray | None, float, bool, str]:
    """Worker: (key, molblock with start geometry, solvent) -> (key, positions, energy, converged, error)."""
    key, block, solvent = task
    try:
        mol = Chem.MolFromMolBlock(block, removeHs=False, sanitize=False)
        relaxed, energy, converged = xtb_relax(mol, solvent=solvent)
        if not same_connectivity(mol, relaxed):
            return key, None, 0.0, False, "connectivity changed during relaxation"
        return key, relaxed, energy, converged, ""
    except Exception as exc:  # noqa: BLE001 - xtb failures are rejections
        return key, None, 0.0, False, f"relaxation failed: {type(exc).__name__}"


class B4Builder(StratumBuilder):
    stratum_id = "B4"
    source_name = "spice"
    defaults = {
        "motif_minimum": 500,  # per motif in MOTIFS (manifest note)
        "max_heavy_atoms": 60,
        "solvent": "water",  # ALPB solvent of the GFN2-xTB relaxation
        "qcml_fraction": 0.25,  # at most this share of B4 from QCML
        "qcml_shards": [3, 4],  # B3 reads shard 0; B7 reads only open-shell records
        "qcml_records": 1_000_000,
        "oversample": 1.3,
        "workers": max(1, (os.cpu_count() or 2) - 1),
    }

    def fetch(self) -> None:
        fetch(spice.URL, self.raw_dir / spice.FILENAME, timeout=3600)
        self.extra_attrs["source_md5"] = spice.MD5

    # -- SPICE -----------------------------------------------------------------

    def _spice_candidates(self) -> list[dict]:
        """One candidate per charged heavy-atom graph: a whole molecule, an ion pair, or a cluster fragment."""
        by_graph: dict[str, dict] = {}
        for info in spice.iter_molecules(self.raw_dir / spice.FILENAME):
            self.funnel["spice_molecules"] += 1
            mol = spice.mapped_mol(info["smiles"])
            if mol is None:
                self.reject("spice: mapped smiles fails to parse")
                continue
            if not _charged(mol):
                continue
            self.funnel["spice_charged_molecules"] += 1
            if [a.GetAtomicNum() for a in mol.GetAtoms()] != info["atomic_numbers"].tolist():
                self.reject("spice: atom order differs from mapped smiles")
                continue
            frags = Chem.GetMolFrags(mol)
            if len(frags) == 1 or (len(frags) == 2 and all(_charged(_sub(mol, f)) for f in frags)):
                parts = [(tuple(range(mol.GetNumAtoms())), "whole")]
            else:
                parts = [(f, "fragment") for f in frags if _charged(_sub(mol, f))]
            for atoms, kind in parts:
                sub = _sub(mol, atoms)
                if not {a.GetAtomicNum() for a in sub.GetAtoms()} <= SUPPORTED_ELEMENTS:
                    self.reject("spice: element outside main group")
                    continue
                if sub.GetNumHeavyAtoms() > self.params["max_heavy_atoms"]:
                    self.reject("spice: too many heavy atoms")
                    continue
                graph = Chem.MolToSmiles(Chem.RemoveHs(sub, sanitize=False))
                prev = by_graph.get(graph)
                # first occurrence wins, except that a whole molecule replaces a fragment
                if prev is None or (prev["kind"] == "fragment" and kind == "whole"):
                    by_graph[graph] = {
                        "name": info["name"], "subset": info["subset"], "smiles": info["smiles"],
                        "atoms": tuple(atoms), "kind": kind, "motifs": motifs(sub),
                        "charge": Chem.GetFormalCharge(sub),
                    }
        out = sorted(by_graph.values(), key=lambda c: (c["name"], c["atoms"]))
        self.funnel["spice_candidates"] = len(out)
        self.funnel["spice_candidates_fragment"] = sum(c["kind"] == "fragment" for c in out)
        return out

    def _spice_records(self, cands: list[dict]) -> list[MoleculeRecord]:
        tasks, start = [], {}
        for c in cands:
            conf_info = spice.lowest_energy_conformer(self.raw_dir / spice.FILENAME, c["name"])
            mol = spice.mapped_mol(c["smiles"])
            conf = Chem.Conformer(mol.GetNumAtoms())
            for i, xyz in enumerate(conf_info["positions"]):
                conf.SetAtomPosition(i, Point3D(*map(float, xyz)))
            mol.AddConformer(conf, assignId=True)
            mol = _sub(mol, c["atoms"])
            key = f"{c['name']}#{c['atoms'][0]}"
            start[key] = (mol, c, conf_info)
            tasks.append((key, Chem.MolToMolBlock(mol), self.params["solvent"]))
        log.info("[B4] relaxing %d SPICE structures with %d workers", len(tasks), self.params["workers"])
        out = []
        with ProcessPoolExecutor(self.params["workers"]) as pool:
            for key, relaxed, _energy, converged, error in pool.map(_relax_one, tasks, chunksize=4):
                if relaxed is None:
                    self.reject(f"spice: {error}")
                    continue
                mol, c, conf_info = start[key]
                conf = mol.GetConformer()
                for i, xyz in enumerate(relaxed):
                    conf.SetAtomPosition(i, Point3D(*map(float, xyz)))
                meta = {
                    "source": "SPICE", "spice_name": c["name"], "subset": c["subset"], "spice_part": c["kind"],
                    "motifs": "|".join(sorted(c["motifs"])), "spice_grad_rms": conf_info["gradient_rms"],
                    "spice_conformer": conf_info["conformer"], "xtb_converged": bool(converged),
                }
                uid = hashlib.sha1(key.encode()).hexdigest()[:12]
                try:
                    record = mol_to_record(mol, f"B4-spice-{uid}", f"spice/{c['name']}", meta)
                except LabelError as exc:
                    self.reject(f"label: {exc}")
                    continue
                if self.accept(record):
                    out.append(record)
        self.funnel["spice_valid"] = len(out)
        return out

    # -- QCML ------------------------------------------------------------------

    def _qcml_records(self) -> list[MoleculeRecord]:
        b3 = self.out_dir / "B3.h5"
        exclude = {r.inchikey for r in StratumReader(b3)} if b3.exists() else set()
        by_graph: dict[str, dict] = {}
        for shard in self.params["qcml_shards"]:
            recs = qcml.load_records(self.cache_dir, self.params["qcml_records"], shard=shard,
                                     keep=lambda r: r["seq"] == 0)
            for r in recs:
                if r["multiplicity"] != 1:
                    continue
                prev = by_graph.get(r["smiles"])
                if prev is None or (r["parent_seq"], r["key_hash"]) < (prev["parent_seq"], prev["key_hash"]):
                    by_graph[r["smiles"]] = r  # one conformer per graph
        out = []
        for smi in sorted(by_graph):
            mol = Chem.MolFromSmiles(smi)
            if mol is None or not _charged(mol):
                continue
            rec = by_graph[smi]
            uid = hashlib.sha1(rec["key_hash"].encode()).hexdigest()[:12]
            meta = {"source": "QCML", "qcml_key": rec["key_hash"], "subset": "QCML",
                    "motifs": "|".join(sorted(motifs(mol)))}
            record = qcml_record(self, rec, f"B4-qcml-{uid}", meta)
            if record is None:
                continue
            if record.inchikey in exclude:
                self.reject("qcml: already in B3")
                continue
            out.append(record)
        self.funnel["qcml_valid"] = len(out)
        return out

    def records(self) -> list[MoleculeRecord]:
        minimum = self.params["motif_minimum"]
        minimums = {m: minimum for m in MOTIFS}
        labels = lambda r: frozenset(r.meta["motifs"].split("|"))  # noqa: E731
        strat = lambda r: (r.meta["source"], r.meta["subset"], int(np.sign(r.total_charge)))  # noqa: E731
        key = lambda r: r.structure_id  # noqa: E731

        qcml_all = self._qcml_records()
        cap = round(self.n * self.params["qcml_fraction"])
        qcml_part, _ = quota_sample(qcml_all, cap, derive_seed(self.seed, "B4", "qcml"), labels, minimums, strat, key)

        # relax only a motif-balanced preselection of SPICE: relaxation is the expensive step
        cands = self._spice_candidates()
        have = {m: sum(m in labels(r) for r in qcml_part) for m in MOTIFS}
        picked, _ = quota_sample(
            cands, int((self.n - len(qcml_part)) * self.params["oversample"]) + 1,
            derive_seed(self.seed, "B4", "spice"), lambda c: c["motifs"],
            {m: max(0, int((minimum - have[m]) * self.params["oversample"])) for m in MOTIFS},
            lambda c: (c["subset"], int(np.sign(c["charge"]))), lambda c: f"{c['name']}#{c['atoms'][0]}",
        )
        spice_part = self._spice_records(picked)

        final, shortfall = quota_sample(
            spice_part + qcml_part, self.n, derive_seed(self.seed, "B4"), labels, minimums, strat, key,
        )
        self.extra_attrs["motif_candidates"] = {
            m: sum(m in c["motifs"] for c in cands) + sum(m in labels(r) for r in qcml_all) for m in MOTIFS
        }
        self.extra_attrs["motif_shortfall"] = shortfall
        if any(shortfall.values()):
            log.warning("[B4] motif minimums not met: %s", {k: v for k, v in shortfall.items() if v})
        return final
