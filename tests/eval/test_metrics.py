import numpy as np

from bond_bench.data.schema import COORDINATION
from bond_bench.eval.core.graph import Graph
from bond_bench.eval.metrics import CLASSES, f1_from_confusion, grade
from bond_bench.eval.prediction import Prediction, Status, from_row, to_row

from ..conftest import embedded_record, flat_record


def _swap_kekule(rec):
    orders = rec.bond_orders.astype(int).copy()
    orders[rec.aromatic] = 3 - orders[rec.aromatic]  # 1 ↔ 2 on the aromatic ring
    return Graph(rec.n_atoms, rec.bonds, orders, rec.formal_charges, [0] * rec.n_atoms, rec.radical_electrons)


def test_kekule_swap_is_resonance_match_not_exact():
    rec = embedded_record("c1ccccc1", "benzene")
    row = grade(rec, "explicit_h", Prediction.ok(_swap_kekule(rec)))
    assert row["valid"] and not row["exact"] and row["resonance_match"] and row["smiles_match"]


def test_equivalent_resonance_forms_score_full_f1():
    rec = embedded_record("c1ccccc1[N+](=O)[O-]", "nitrobenzene")
    g = _swap_kekule(rec)
    nitro = np.isin(rec.atomic_numbers[g.bonds], (7, 8)).all(axis=1)
    orders = g.orders.copy()
    orders[nitro] = 3 - orders[nitro]  # the other nitro placement
    o = np.flatnonzero(rec.atomic_numbers == 8)
    charges = g.charges.copy()
    charges[o] = charges[o[::-1]]
    swapped = Graph(g.n, g.bonds, orders, charges, g.hydrogens, g.radicals)
    row = grade(rec, "explicit_h", Prediction.ok(swapped))
    assert not row["exact"] and row["smiles_match"]
    assert f1_from_confusion(row["confusion"])["f1_macro"] == 1.0


def test_charge_separated_form_is_not_equivalent():
    rec = embedded_record("CC(C)=O", "acetone")
    g = Graph.from_record(rec)
    co = np.isin(rec.atomic_numbers[g.bonds], (6, 8)).all(axis=1) & (g.orders == 2)
    i, j = g.bonds[co][0]
    orders, charges = g.orders.copy(), g.charges.copy()
    orders[co] = 1
    charges[[i, j]] = (1, -1) if rec.atomic_numbers[i] == 6 else (-1, 1)
    row = grade(rec, "explicit_h", Prediction.ok(Graph(g.n, g.bonds, orders, charges, g.hydrogens, g.radicals)))
    assert f1_from_confusion(row["confusion"])["f1_macro"] < 1.0


def test_exact_and_confusion_bookkeeping():
    rec = embedded_record("C=CC#N", "acrylonitrile")
    row = grade(rec, "explicit_h", Prediction.ok(Graph.from_record(rec)))
    assert row["exact"] and row["valid"]
    c = np.array(row["confusion"]).reshape(len(CLASSES), len(CLASSES))
    assert c.trace() == c.sum() == 3  # heavy-atom bonds only
    f1 = f1_from_confusion(c)
    assert f1["f1_macro"] == 1.0 and f1["conn_precision"] == 1.0


def test_failed_prediction_counts_missing_bonds():
    rec = embedded_record("CCO", "ethanol")
    row = grade(rec, "explicit_h", Prediction.fail(Status.INFEASIBLE, "charge"))
    assert not row["valid"] and not row["exact"]
    assert f1_from_confusion(row["confusion"])["conn_recall"] == 0.0


def test_stripped_grading_uses_h_counts():
    rec = embedded_record("CC(=O)O", "acetic acid")
    stripped = rec.strip_hydrogens()
    g = Graph.from_record(stripped)
    assert grade(rec, "stripped", Prediction.ok(g))["exact"]
    wrong = Graph(g.n, g.bonds, g.orders, g.charges, g.hydrogens + 1, g.radicals)
    row = grade(rec, "stripped", Prediction.ok(wrong))
    assert not row["valid"] and row["h_correct"] == 0


def test_tautomer_fields():
    rec = embedded_record("Oc1ccccn1", "hp")
    other = embedded_record("O=c1cccc[nH]1", "pyridone")
    row = grade(rec, "explicit_h", Prediction.ok(Graph.from_record(rec)), {rec.smiles, other.smiles}, other.smiles)
    assert row["taut_accept"] and not row["taut_pref"]


def test_prediction_row_roundtrip():
    rec = embedded_record("CC(=O)[O-]", "acetate")
    g = Graph.from_record(rec)
    p = Prediction.ok(g, alternatives=[g, g], margin=np.ones(len(g.bonds)), flags=["prior_tied"], extra={"a": 1})
    back = from_row(to_row(rec.structure_id, p), rec.n_atoms)
    assert back.graph == g and back.alternatives == [g, g] and back.flags == ["prior_tied"] and back.extra == {"a": 1}


def _with(g, **kw):
    return Graph(g.n, kw.get("bonds", g.bonds), kw.get("orders", g.orders), kw.get("charges", g.charges),
                 kw.get("hydrogens", g.hydrogens), kw.get("radicals", g.radicals))


def test_coordination_class_credits_any_metal_ligand_bond():
    rec = flat_record("[Cl-]->[Pd+2](<-[Cl-])(<-[NH3])<-[NH3]", "pd", accept_smiles='["x"]')
    g = Graph.from_record(rec)
    exact = grade(rec, "explicit_h", Prediction.ok(g))
    assert exact["valid"] and exact["exact"] and exact["smiles_match"] and exact["accept_match"]
    assert exact["metal_ox_correct"] == exact["n_metals"] == 1
    f1 = f1_from_confusion(exact["confusion"])
    assert f1["f1_9"] == 1.0 and np.isnan(f1["f1_macro"])  # no ligand bonds between heavy atoms
    # a method that draws covalent M–L single bonds still gets the coordination class right
    single = _with(g, orders=np.where(g.orders == COORDINATION, 1, g.orders), charges=np.zeros(g.n))
    row = grade(rec, "explicit_h", Prediction.ok(single))
    assert not row["valid"] and f1_from_confusion(row["confusion"])["f1_9"] == 1.0
    assert row["metal_ox_correct"] == 0


def test_macro_f1_excludes_coordination():
    c = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    c[1, 1] = c[4, 4] = 3
    c[4, 0] = 3  # half the coordination bonds missed
    f1 = f1_from_confusion(c)
    assert f1["f1_macro"] == 1.0 and f1["f1_9"] < 1.0


def test_ligand_resonance_is_aligned_next_to_a_metal():
    rec = flat_record("O=C[O-]->[Cu+2]<-[O-]C=O", "cu-formate")  # O-bound formates
    g = Graph.from_record(rec)
    co = np.isin(rec.atomic_numbers[g.bonds], (6, 8)).all(axis=1)
    o = np.flatnonzero(rec.atomic_numbers == 8)
    # flip both carboxylates: the other C=O / O⁻ placement
    flipped = _with(g, orders=np.where(co, 3 - g.orders, g.orders),
                    charges=np.where(np.isin(np.arange(g.n), o), np.where(g.charges == -1, 0, -1), g.charges))
    row = grade(rec, "explicit_h", Prediction.ok(flipped))
    assert f1_from_confusion(row["confusion"])["f1_macro"] == 1.0


def test_radical_scored_on_aligned_resonance_form():
    rec = flat_record("[CH2]C=C", "allyl", multiplicity=2)
    g = Graph.from_record(rec)
    c = np.flatnonzero(rec.atomic_numbers == 6)
    cc = np.isin(g.bonds, c).all(axis=1)
    moved = _with(g, orders=np.where(cc, 3 - g.orders, g.orders),
                  radicals=np.where(np.isin(np.arange(g.n), c[[0, 2]]), 1 - g.radicals, g.radicals))
    row = grade(rec, "explicit_h", Prediction.ok(moved))
    assert row["valid"] and row["resonance_match"] and row["radical_sites_correct"]
    assert row["radical_correct"] == 3 and f1_from_confusion(row["confusion"])["f1_macro"] == 1.0
    none = grade(rec, "explicit_h", Prediction.ok(_with(g, radicals=np.zeros(g.n))))
    assert not none["valid"] and not none["radical_sites_correct"]


def test_less_charge_separated_form_is_accepted():
    ylide = embedded_record("C[P+](C)(C)[CH2-]", "ylide")
    g = Graph.from_record(ylide)
    pc = (np.sort(ylide.atomic_numbers[g.bonds], axis=1) == (6, 15)).all(axis=1) & (g.charges[g.bonds] != 0).all(axis=1)
    neutral = _with(g, orders=np.where(pc, 2, g.orders), charges=np.zeros(g.n))
    row = grade(ylide, "explicit_h", Prediction.ok(neutral))
    assert row["valid"] and row["resonance_match"] and f1_from_confusion(row["confusion"])["f1_macro"] == 1.0
    assert row["charge_correct"] == row["n_ligand_heavy"]


def test_more_charge_separated_form_is_not_a_resonance_match():
    rec = embedded_record("CC(C)=O", "acetone")
    g = Graph.from_record(rec)
    co = np.isin(rec.atomic_numbers[g.bonds], (6, 8)).all(axis=1) & (g.orders == 2)
    i, j = g.bonds[co][0]
    charges = g.charges.copy()
    charges[[i, j]] = (1, -1) if rec.atomic_numbers[i] == 6 else (-1, 1)
    row = grade(rec, "explicit_h", Prediction.ok(_with(g, orders=np.where(co, 1, g.orders), charges=charges)))
    assert row["valid"] and not row["resonance_match"]
