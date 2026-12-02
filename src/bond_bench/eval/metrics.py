"""Per-structure grading of a prediction against the reference label (§5, protocol E)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from ..data.chem import LabelError, identifiers, record_to_mol
from ..data.schema import COORDINATION, METALS, MoleculeRecord
from .core.canon import same_resonance_class
from .core.graph import Graph
from .core.ilp import DecodeSpec, Objective, decode
from .core.validity import check
from .prediction import Prediction, Status
from .query import Observation

#: Bond classes of the per-pair confusion matrix (0 = no bond).
CLASSES = (0, 1, 2, 3, COORDINATION)
_CLASS_INDEX = {k: i for i, k in enumerate(CLASSES)}


def reference(record: MoleculeRecord, observation: Observation | str) -> MoleculeRecord:
    return record.strip_hydrogens() if Observation(observation) is Observation.STRIPPED else record


def metal_mask(z: np.ndarray) -> np.ndarray:
    return np.isin(np.asarray(z), list(METALS))


def graph_smiles(z: np.ndarray, positions: np.ndarray, g: Graph, total_charge: int) -> str | None:
    """Canonical heavy-atom SMILES of a predicted graph (same path as the labels)."""
    bonds = g.bonds.copy()
    # Graph stores i < j; a dative bond must run from the donor to the metal
    flip = (g.orders == COORDINATION) & metal_mask(z)[bonds[:, 0]] if len(bonds) else np.zeros(0, dtype=bool)
    bonds[flip] = bonds[flip][:, ::-1]
    rec = MoleculeRecord(
        structure_id="", source_id="", atomic_numbers=z, positions=positions,
        formal_charges=g.charges, bonds=bonds, bond_orders=g.orders,
        aromatic=np.zeros(len(g.orders), dtype=bool), implicit_hydrogens=g.hydrogens,
        radical_electrons=g.radicals, total_charge=total_charge,
    )
    try:
        return identifiers(record_to_mol(rec))[0]
    except (LabelError, Exception):  # RDKit raises several types
        return None


def closest_label_form(
    z: np.ndarray, total_charge: int, ref: Graph, pred: Graph | None, time_limit: float = 10.0
) -> Graph:
    """Member of the label's equivalent-resonance class that best agrees with ``pred``.

    The class is that of ``ml.labels.label_class``: same supp B, h and Σr,
    octet states, and never more charge-separated (Σ|q|) than the label
    (Kekulé alternatives, the two nitro or carboxylate placements, ylide
    P⁺–C⁻ vs P=C, allyl radical positions, ...). Among those, the member
    agreeing with ``pred`` on the most label bonds is chosen, then the least
    charge-separated. Metal centres, their coordination bonds and their
    charges are held fixed; only the ligands are re-assigned. Ties, solver
    failures and other bond codes keep the label itself.
    """
    if pred is None:
        return ref
    z = np.asarray(z)
    metal = metal_mask(z)
    lig_bond = ~(metal[ref.bonds].any(axis=1)) if len(ref.bonds) else np.zeros(0, dtype=bool)
    if not np.isin(ref.orders[lig_bond], (1, 2, 3)).all():
        return ref
    p = pred.bond_dict()
    want_all = np.array([p.get((int(i), int(j)), 0) for i, j in ref.bonds.tolist()], dtype=np.int64)
    want = want_all[lig_bond]
    if not np.any((want != ref.orders[lig_bond]) & np.isin(want, (1, 2, 3))):
        return ref  # no other member can agree on more bonds
    keep = np.flatnonzero(~metal)
    remap = np.full(len(z), -1, dtype=np.int64)
    remap[keep] = np.arange(len(keep))
    edges = remap[ref.bonds[lig_bond]]
    charges = ref.charges[keep]
    allowed = np.ones((len(edges), 4), dtype=bool)
    allowed[:, 0] = False
    spec = DecodeSpec(
        z[keep], int(total_charge) - int(ref.charges[metal].sum()), edges, allowed=allowed,
        hydrogens=ref.hydrogens[keep], radicals=int(ref.radicals[keep].sum()), table="octet",
        c_max=max(1, int(np.abs(charges).max(initial=0))), time_limit=time_limit,
        charge_sep_max=int(np.abs(charges).sum()),
    )
    agree = (np.arange(4)[None, :] == want[:, None]).astype(np.float64)
    res = decode(spec, [
        Objective(edge=agree, name="agreement"),
        Objective(atom=lambda i, st, eta: -abs(st.charge), name="min Σ|q|"),
    ])
    if res.status != "ok" or res.best is None:
        return ref
    best = res.best.graph
    if (best.orders == want).sum() <= (ref.orders[lig_bond] == want).sum():
        return ref
    orders = ref.orders.copy()
    orders[lig_bond] = best.orders  # same edge order: ref.bonds is sorted and remap is monotone
    q, r = ref.charges.copy(), ref.radicals.copy()
    q[keep], r[keep] = best.charges, best.radicals
    return Graph(ref.n, ref.bonds, orders, q, ref.hydrogens, r)


def coordination_view(g: Graph, z: np.ndarray) -> Graph:
    """Any bond between a metal and a non-metal becomes the coordination class."""
    if not len(g.bonds):
        return g
    metal = metal_mask(z)
    ml = metal[g.bonds].sum(axis=1) == 1
    if not ml.any():
        return g
    return Graph(g.n, g.bonds, np.where(ml, COORDINATION, g.orders), g.charges, g.hydrogens, g.radicals)


def confusion(pred: Graph | None, ref: Graph, heavy: np.ndarray) -> np.ndarray:
    """Per-pair confusion (true class × predicted class) over heavy-atom pairs in supp B ∪ supp B*."""
    c = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    r = {k: v for k, v in ref.bond_dict().items() if heavy[k[0]] and heavy[k[1]]}
    p = {k: v for k, v in (pred.bond_dict() if pred else {}).items() if heavy[k[0]] and heavy[k[1]]}
    for pair in set(r) | set(p):
        true = r.get(pair, 0)
        if true not in _CLASS_INDEX:
            raise ValueError(f"label bond order code {true} outside {CLASSES}")
        # an unknown predicted code is already invalid; it counts as no bond here
        c[_CLASS_INDEX[true], _CLASS_INDEX.get(p.get(pair, 0), 0)] += 1
    return c


def _accepted(record: MoleculeRecord) -> set[str] | None:
    raw = record.meta.get("accept_smiles")
    if not raw:
        return None
    return set(json.loads(raw)) if isinstance(raw, str) else set(raw)


def grade(
    record: MoleculeRecord,
    observation: Observation | str,
    pred: Prediction,
    group_smiles: set[str] | None = None,
    pref_smiles: str | None = None,
) -> dict[str, Any]:
    """Metric row for one prediction. Atoms are index-aligned with the label."""
    ref_rec = reference(record, observation)
    ref = Graph.from_record(ref_rec)
    z = ref_rec.atomic_numbers
    heavy = z != 1
    metal = metal_mask(z)
    ligand = heavy & ~metal
    g = pred.graph if pred.status is Status.OK else None
    row: dict[str, Any] = {
        "structure_id": record.structure_id,
        "observation": str(Observation(observation)),
        "status": str(pred.status),
        "reason": pred.reason,
        "runtime_s": pred.runtime_s,
        "n_atoms": int(len(z)),
        "n_heavy": int(heavy.sum()),
        "n_ligand_heavy": int(ligand.sum()),
        "prior_tied": "prior_tied" in pred.flags,
        "n_alternatives": len(pred.alternatives),
    }
    invalid = (
        check(z, ref_rec.total_charge, g, multiplicity=ref_rec.multiplicity) if g is not None else "no prediction"
    )
    row["valid"] = invalid is None
    row["invalid_reason"] = invalid or ""
    row["exact"] = g is not None and g == ref
    # same support and h, same Σr, and no more charge separation than the label
    row["resonance_match"] = bool(
        row["valid"] and same_resonance_class(g, ref)
        and g.radicals.sum() == ref.radicals.sum()
        and np.abs(g.charges).sum() <= np.abs(ref.charges).sum()
    )
    row["connectivity_match"] = g is not None and np.array_equal(g.bonds, ref.bonds)
    row["alternatives_hit"] = any(a == ref for a in pred.alternatives) or row["exact"]
    smiles = graph_smiles(z, ref_rec.positions, g, ref_rec.total_charge) if g is not None else None
    row["smiles"] = smiles or ""
    row["smiles_match"] = smiles is not None and smiles == record.smiles
    # bond orders, charges and radicals are graded against the equivalent
    # resonance form closest to the prediction
    label = closest_label_form(z, ref_rec.total_charge, ref, g)
    row["confusion"] = confusion(
        coordination_view(g, z) if g is not None else None, coordination_view(label, z), heavy
    ).reshape(-1).tolist()
    if g is not None:
        row["charge_correct"] = int((g.charges[ligand] == label.charges[ligand]).sum())
        row["h_correct"] = int((g.hydrogens[heavy] == ref.hydrogens[heavy]).sum())
    else:
        row["charge_correct"] = row["h_correct"] = 0
    if metal.any():
        row["n_metals"] = int(metal.sum())
        row["metal_ox_correct"] = int((g.charges[metal] == ref.charges[metal]).sum()) if g is not None else 0
    if ref.radicals.any() or ref_rec.multiplicity > 1:
        row["radical_correct"] = int((g.radicals[heavy] == label.radicals[heavy]).sum()) if g is not None else 0
        row["radical_sites_correct"] = bool(g is not None and np.array_equal(g.radicals, label.radicals))
    if group_smiles is not None:
        row["taut_accept"] = smiles is not None and smiles in group_smiles
        row["taut_pref"] = smiles is not None and smiles == pref_smiles
    accepted = _accepted(record)
    if accepted is not None:
        row["accept_match"] = smiles is not None and (smiles in accepted or smiles == record.smiles)
    return row


def f1_from_confusion(c: np.ndarray) -> dict[str, float]:
    """Per-class F1 for bond classes 1–3 and 9, macro F1 over 1–3, connectivity P/R.

    The coordination class (9) is reported as ``f1_9`` but kept out of
    ``f1_macro``, so macro F1 is comparable between strata with and without
    metals. Connectivity counts every bonded class, coordination included.
    """
    c = np.asarray(c, dtype=np.float64).reshape(len(CLASSES), len(CLASSES))
    out: dict[str, float] = {}
    f1s = []
    for idx, k in enumerate(CLASSES):
        if k == 0:
            continue
        tp, fp, fn = c[idx, idx], c[:, idx].sum() - c[idx, idx], c[idx, :].sum() - c[idx, idx]
        if tp + fp + fn == 0:
            continue
        f1 = 2 * tp / (2 * tp + fp + fn)
        out[f"f1_{k}"] = f1
        if k != COORDINATION:
            f1s.append(f1)
    out["f1_macro"] = float(np.mean(f1s)) if f1s else float("nan")
    bonded_true, bonded_pred = c[1:, :].sum(), c[:, 1:].sum()
    both = c[1:, 1:].sum()
    out["conn_precision"] = both / bonded_pred if bonded_pred else float("nan")
    out["conn_recall"] = both / bonded_true if bonded_true else float("nan")
    return out
