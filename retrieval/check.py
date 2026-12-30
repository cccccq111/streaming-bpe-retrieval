"""Standard-library grouped replay and paired uncertainty for the fixed gallery."""

import csv, random, statistics, argparse, io
from pathlib import Path
from collections import defaultdict

base = Path(__file__).resolve().parent


def read(f):
    with (base / f).open() as stream:
        return list(csv.DictReader(stream))


q = read("queries.csv")
s = read("summary.csv")
assert len(q) == 18684 and len(s) == 36
assert len({tuple(r[k] for k in ("domain", "index", "source", "target", "arm")) for r in q}) == len(
    q
)
for r in s:
    a = [
        t
        for t in q
        if (
            r["by"] == "all"
            or (r["by"] == "domain" and r["group"] == t["domain"])
            or (r["by"] == "direction" and r["group"] == t["source"] + "-" + t["target"])
        )
        and r["arm"] == t["arm"]
    ]
    counts = lambda k: sum(int(t[k]) for t in a)
    assert int(r["cases"]) == int(r["untied_cases"]) == len(a)
    assert counts("ref_tie") == counts("query_tie") == 0
    for f, g in [
        ("vector_errors", "vector_error"),
        ("feature_errors", "feature_error"),
        ("top1_changes", "top1_changed"),
        ("shared_neighbors", "overlap10"),
    ]:
        assert int(r[f]) == counts(g)
    assert float(r["top1_pct"]) == round(100 * counts("top1_changed") / len(a), 6)
    assert float(r["overlap_pct"]) == round(10 * counts("overlap10") / len(a), 6)
    if r["arm"] == "G2":
        assert not (
            counts("vector_error") or counts("feature_error") or counts("top1_changed")
        ) and counts("overlap10") == 10 * len(a)
docs = defaultdict(lambda: [0, 0, 0, 0, 0])
for t in q:
    a = docs[t["domain"], int(t["index"])]
    if t["arm"] != "G2":
        i = 0 if t["arm"] == "per_id" else 1
        a[i] += int(t["top1_changed"])
        a[2 + i] += int(t["overlap10"])
    a[4] += 1
assert len(docs) == 1038 and all(z[4] == 18 for z in docs.values())
groups = defaultdict(list)
for (d, j), v in sorted(docs.items()):
    groups[d].append(v)


def values(x):
    a, b, c, d, n = map(sum, zip(*x))
    return (100 * a / 6228, 100 * b / 6228, 100 * (a - b) / 6228, 10 * c / 6228, 10 * d / 6228)


rng = random.Random(67203)
runs = [
    values([item for group in groups.values() for item in rng.choices(group, k=len(group))])
    for _ in range(5000)
]
buff = io.StringIO()
w = csv.writer(buff, lineterminator="\n")
w.writerow(["metric", "estimate", "lo", "hi"])
for name, v, samples in zip(
    [
        "per_id_top1_pct",
        "aligned_top1_pct",
        "difference_pp",
        "per_id_overlap_pct",
        "aligned_overlap_pct",
    ],
    values(list(docs.values())),
    zip(*runs),
):
    q = statistics.quantiles(samples, n=40, method="inclusive")
    w.writerow([name, *[round(x, 6) for x in (v, q[0], q[-1])]])
f = base / "intervals.csv"
ap = argparse.ArgumentParser()
ap.add_argument("--check", action="store_true")
if ap.parse_args().check:
    assert f.read_text() == buff.getvalue()
else:
    f.write_bytes(buff.getvalue().encode())
print(buff.getvalue())
