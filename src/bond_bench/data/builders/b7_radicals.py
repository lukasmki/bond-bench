"""B7: open-shell main-group molecules (radicals), labeled with per-atom unpaired electrons.

QCML computes charge/spin variants of its graphs; for open-shell equilibrium
structures (GFN0-optimized, DFT single point) the source SMILES places the
unpaired electrons (``[CH2]``, ``[O]``). The label is that graph, kept only
if it places exactly m − 1 unpaired electrons (the high-spin Lewis form that
``Query.unpaired_electrons`` assumes) and the geometry's connectivity matches.

Each record's ``radical_kind`` names the radical centre's element(s), with
``/conj`` when a radical centre is next to a multiple or aromatic bond (its
spin is delocalized over a resonance class, e.g. allyl or benzyl).
"""

from __future__ import annotations

import hashlib

from rdkit import Chem

from ..chem import record_to_mol
from ..sampling import derive_seed, stratified_sample
from ..schema import MoleculeRecord
from ..sources import qcml
from .base import StratumBuilder
from .qcml_common import qcml_record


def radical_kind(record: MoleculeRecord) -> str:
    mol = record_to_mol(record)
    centres = [a for a in mol.GetAtoms() if a.GetNumRadicalElectrons()]
    elements = "+".join(sorted({a.GetSymbol() for a in centres}))
    conjugated = any(
        b.GetBondType() != Chem.BondType.SINGLE or b.GetIsAromatic()
        for a in centres for n in a.GetNeighbors() for b in n.GetBonds()
    )
    return f"{elements}/conj" if conjugated else elements


class B7Builder(StratumBuilder):
    stratum_id = "B7"
    source_name = "qcml"
    defaults = {
        # QCML shards read and records per shard prefix (~0.45% are equilibrium,
        # ~13% of those open-shell).
        "qcml_shards": [0, 1, 2],
        "qcml_records": 2_000_000,
        "max_multiplicity": 3,
    }

    def fetch(self) -> None:
        """QCML prefixes are range-downloaded on first read."""

    def _qcml(self) -> list[MoleculeRecord]:
        keep = lambda r: r["seq"] == 0  # noqa: E731
        by_graph: dict[str, dict] = {}
        for shard in self.params["qcml_shards"]:
            recs = qcml.load_records(self.cache_dir, self.params["qcml_records"], shard=shard, keep=keep)
            self.funnel[f"qcml_equilibrium_shard{shard}"] = len(recs)
            for r in recs:
                if r["multiplicity"] == 1:
                    continue
                if r["multiplicity"] > self.params["max_multiplicity"]:
                    self.reject("multiplicity above max")
                    continue
                prev = by_graph.get(r["smiles"])
                if prev is None or (r["parent_seq"], r["key_hash"]) < (prev["parent_seq"], prev["key_hash"]):
                    by_graph[r["smiles"]] = r  # one conformer per graph
        self.funnel["qcml_open_shell_graphs"] = len(by_graph)
        out = []
        for smi in sorted(by_graph):
            rec = by_graph[smi]
            uid = hashlib.sha1(rec["key_hash"].encode()).hexdigest()[:12]
            meta = {"source": "QCML", "qcml_key": rec["key_hash"]}
            record = qcml_record(self, rec, f"B7-qcml-{uid}", meta, open_shell=True)
            if record is not None:
                record.meta["radical_kind"] = radical_kind(record)
                out.append(record)
        self.funnel["qcml_valid"] = len(out)
        return out

    def records(self) -> list[MoleculeRecord]:
        candidates = self._qcml()
        return stratified_sample(
            candidates, self.n, derive_seed(self.seed, "B7"),
            stratum=lambda r: (r.meta["radical_kind"], r.multiplicity, r.meta["source"]),
            key=lambda r: r.structure_id,
        )
