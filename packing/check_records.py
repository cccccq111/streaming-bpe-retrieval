"""Reconcile the supplied inventory, pair counts and per-position data offline."""

import csv
from pathlib import Path
from collections import Counter


def read(name):
    with (Path(__file__).parent / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


inv = read("inventory")
assert {x["source"]: int(x["u_ids"]) for x in inv} == {"gpt": 0, "qwen": 1915, "tulu": 1928}
for x in inv:
    assert int(x["singleton_bytes"]) == 256
    assert all(int(x[k]) == 0 for k in ("multiple_u_ids", "non_extra_u_ids", "shape_failures"))
for src in ("qwen", "tulu"):

    def select(name):
        return [x for x in read(name) if x["source"] == src]

    summary = select("summary")
    (total,) = [x for x in summary if x["group"] == "all"]
    rows = [x for x in summary if x["group"] != "all"]
    assert len(rows) == 6
    for k in list(total)[2:]:
        assert int(total[k]) == sum(int(x[k]) for x in rows), (src, k)
    for k, n in dict(
        inputs=5414,
        extra=124041,
        native_visible_extra=113,
        forced_visible_extra=1,
        individually_hideable=124040,
        max_hidden=124040,
        conflict=0,
        min_visible_extra=1,
    ).items():
        assert int(total[k]) == n, (src, k)
    pairs = select("pairs")
    cases = select("native_visible")
    assert len(pairs) == 64 and len(cases) == 113
    assert len({(x["group"], x["row"], x["offset"]) for x in cases}) == 113
    assert sum(int(x["occurrences"]) > 0 for x in pairs) == 32
    assert sum(int(x["occurrences"]) for x in pairs) == int(total["extra"])
    assert sum(int(x["hideable"]) for x in pairs) == int(total["max_hidden"])
    count = Counter(x["pair_hex"] for x in cases)
    forced = Counter(x["pair_hex"] for x in cases if int(x["forced"]))
    assert forced == {"5e0a": 1}
    for x in pairs:
        k = x["pair_hex"]
        assert int(x["native_visible"]) == count[k]
        assert int(x["forced_visible"]) == forced[k]
        assert int(x["hideable"]) + forced[k] == int(x["occurrences"])
        if k == "5e0a":
            assert int(x["occurrences"]) == 7 and x["sole_hex"] == "205e0a"
    print(src, "verified inventory, groups, pairs and native visible marks")
