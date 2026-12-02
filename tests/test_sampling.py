from bond_bench.data.sampling import quota_sample


def _items():
    # 40 plain items, 10 "a", 3 "b" (one carrying both)
    items = [(f"p{i}", frozenset()) for i in range(40)]
    items += [(f"a{i}", frozenset({"a"})) for i in range(10)]
    items += [("ab", frozenset({"a", "b"})), ("b1", frozenset({"b"})), ("b2", frozenset({"b"}))]
    return items


def test_quota_sample_meets_minimums_and_size():
    picked, short = quota_sample(_items(), 20, 0, lambda it: it[1], {"a": 5, "b": 3}, lambda it: "x", lambda it: it[0])
    assert len(picked) == 20 and short == {"a": 0, "b": 0}
    assert sum("a" in it[1] for it in picked) >= 5 and sum("b" in it[1] for it in picked) == 3


def test_quota_sample_reports_shortfall_and_is_deterministic():
    args = (_items(), 20, 3, lambda it: it[1], {"b": 5}, lambda it: "x", lambda it: it[0])
    picked, short = quota_sample(*args)
    assert short == {"b": 2} and len(picked) == 20
    assert quota_sample(*args)[0] == picked
