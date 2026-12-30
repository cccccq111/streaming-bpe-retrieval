"""Check every row of the Orange inputs independently of the renderer."""

from pathlib import Path
from collections import Counter
from math import isclose, fsum
import csv

if not __debug__:
    raise RuntimeError("Do not disable assertions")
P = Path(__file__).resolve().parent


def source(file):
    with (P / file).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def frame(name, size):
    with (P / "Orange" / (name + ".tab")).open(encoding="utf-8-sig") as f:
        reader = csv.reader(f, delimiter="\t")
        header, types, roles = next(reader), next(reader), next(reader)
        assert len(header) == len(types) == len(roles) and not any(roles)
        rows = [dict(zip(header, row, strict=True)) for row in reader]
    assert len(rows) == size
    return rows


def close(a, b):
    assert isclose(float(a), float(b), rel_tol=2e-12, abs_tol=1e-10), (a, b)


s = source("online/streams.csv")
a = source("online/pending.csv")
d = frame("Fig1", 25548)
for k in ["G0", "G1", "G2", "All564"]:
    for pop in ["arrivals", "streams"]:
        h = (
            Counter(int(r["peak_" + k]) for r in s)
            if pop == "streams"
            else Counter({int(r["bytes"]): int(r["arrivals"]) for r in a if r["rule"] == k})
        )
        n = sum(h.values())
        assert n == (16242 if pop == "streams" else 8763946)
        group = [x for x in d if x["population"] == pop and x["rule"] == k]
        assert [int(x["threshold"]) for x in group] == sorted(set(h) | {1})
        running = 0
        for r in reversed(group):
            running += h[int(r["threshold"])]
            assert int(r["at_least"]) == running and int(r["total"]) == n
            close(r["percentage"], 100 * running / n)
        assert running == n
print("Fig. 1 verified at all 25,548 thresholds across panels and rules.")
v = source("domain_study/paired.csv")
d = frame("Fig2", 24)
assert len({(r["group"], r["measure"], r["rule"]) for r in d}) == 24
for r in d:
    (a,) = [x for x in v if x["domain"] == r["group"] and x["metric"] == r["measure"]]
    assert a["documents"] == r["documents"] and a["replicates"] == "5000"
    for f, suf in [("mean", ""), ("lo", "_lo"), ("hi", "_hi")]:
        close(r[f], a[r["rule"] + suf])
print("Fig. 2 verified for all group means and interval limits.")
a = source("perturbation/summary.csv")
b = source("extended_guard/linear.csv")
offsets = {
    int(r["distance_from_last"]): int(r["sum_byte_offsets"])
    for r in source("perturbation/offsets.csv")
}
f0 = int(source("perturbation/predictions.csv")[0]["baseline_first_byte_singletons"])
b0 = int(a[0]["early_singleton_bytes"])
b2 = int(b[0]["early_singleton_bytes"])
f2 = int(b[-1]["early_singleton_bytes"])
n = int(b[0]["source_bytes"])
for i, r in enumerate(frame("Fig3_model", 2001)):
    p = i / 2000
    close(r["probability_pct"], 100 * p)
    close(r["G0_early"], 100 * (1 - p) * fsum(z * p**j for j, z in offsets.items()) / n)
    close(r["G2_early"], 100 * int(b[0]["early_bytes"]) / n)
    close(r["G0_single"], 100 * ((1 - p) * f0 + (1 - p) ** 2 * (b0 - f0)) / n)
    close(r["G2_single"], 100 * (b2 - p * (b2 - f2)) / n)
for i, r in enumerate(frame("Fig3_observed", 5)):
    assert int(r["probability_pct"]) == i * 25
    for label, x in [("G0", a[i]), ("G2", b[i])]:
        assert x["pct"] == r["probability_pct"]
        close(r[label + "_early"], 100 * int(x["early_bytes"]) / int(x["source_bytes"]))
        close(r[label + "_single"], 100 * int(x["early_singleton_bytes"]) / int(x["source_bytes"]))
print("Fig. 3 verified at 2,001 probabilities and all five measured settings.")
