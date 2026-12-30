"""Verify selected manuscript claims directly from archived CSV observations.

Run python verify_claims.py at the repository root or pass --data PATH.
Python 3.10+ standard library only. This is a read-only numerical audit.
It does not open original text inputs, rerun tokenizers or fit a search index.
"""

import argparse
import csv
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import permutations
from pathlib import Path

SOURCES = ("gpt", "qwen", "tulu")
DIRECTIONS = set(permutations(SOURCES, 2))


def rows(root, name):
    with (root / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def peaks(root):
    counts = Counter()
    maxima = defaultdict(int)
    g2 = {}
    for r in rows(root, "online/streams"):
        key = r["source"], r["group"], int(r["index"])
        assert key not in g2
        a, b, c = (int(r["peak_" + arm]) for arm in ("G0", "G1", "G2"))
        assert 0 < c <= b <= a <= int(r["bytes"])
        g2[key] = c
        maxima[key[1]] = max(maxima[key[1]], c)
        counts["G0"] += c == a
        counts["G1"] += c == b
    assert len(g2) == 16242 and (counts["G0"], counts["G1"]) == (660, 4632)
    peak = max(g2.values())
    assert (peak, maxima["stress"]) == (6729, 444)
    assert {k for k, v in g2.items() if v == peak} == {(s, "code", 668) for s in SOURCES}
    (file,) = (r for r in rows(root, "panel/manifest") if int(r["index"]) == 668)
    assert (
        file["source"] == "go" and file["relative_path"] == "src/cmd/internal/obj/ppc64/anames.go"
    )
    print(
        f"G2 peak {peak:,} bytes on {file['relative_path']} for all three sources. "
        f"Stress maximum {maxima['stress']} bytes."
    )
    print(
        f"Equal stream peaks out of {len(g2):,}: G2 vs G0 {counts['G0']:,}, "
        f"G2 vs G1 {counts['G1']:,}."
    )


def singleton_coverage(root):
    # Compute ratios after pooling source bytes. Subtract before rounding.
    rates = {}
    for arm, name in (("G0", "documents"), ("G2", "g2_documents")):
        total, single, seen = Counter(), Counter(), set()
        for r in rows(root, "domain_study/" + name):
            d = r["domain"]
            key = d, r["index"]
            assert key not in seen
            seen.add(key)
            for src in SOURCES:
                size, bytes_used = (
                    int(r[src + "_source_bytes"]),
                    int(r[src + "_early_singleton_bytes"]),
                )
                assert 0 <= bytes_used <= size
                total[d] += size
                single[d] += bytes_used
        assert len(seen) == 5414 and sum(total.values()) == 30863103
        for d in total:
            rates[arm, d] = Fraction(100 * single[d], total[d])
    for r in rows(root, "domain_study/paired"):
        if r["metric"] == "singleton_byte_pct" and r["domain"] != "all":
            for arm in ("G0", "G2"):
                assert round(rates[arm, r["domain"]], 6) == Fraction(r[arm])
    diff = [rates["G2", d] - rates["G2", "code"] for d in ("wiki", "finqa")]
    stress = [rates[g, "stress"] for g in ("G0", "G2")]
    values = [f"{float(v):.2f}" for v in diff + stress]
    assert values == ["63.38", "57.85", "8.75", "8.91"]
    print(
        f"G2 singleton coverage above code: WikiText-2 {values[0]} pp, FinQA {values[1]} pp. "
        f"Stress: {values[2]}% (G0) to {values[3]}% (G2)."
    )


def expansion(root):
    # Signed prediction residual in percentage points, retaining exact ratios.
    residual = {}
    pooled, nbytes, observed = Counter(), Counter(), Counter()
    for r in rows(root, "extended_guard/linear_seeds"):
        p, seed = int(r["pct"]), r["seed"]
        assert (p, seed) not in residual
        b, f, n, y = (
            int(r[c])
            for c in (
                "baseline_singleton_bytes",
                "one_byte_singleton_bytes",
                "source_bytes",
                "early_singleton_bytes",
            )
        )
        assert (b, f, n) == (1500820, 420, 3285312)
        pred = f + Fraction(100 - p, 100) * (b - f)
        residual[p, seed] = 100 * (y - pred) / n
        pooled[p] += 100 * (y - pred)
        nbytes[p] += n
        observed[p] += y
    mid = (25, 50, 75)
    design = {(p, str(s)) for p in mid for s in (17, 43, 101)}
    assert set(residual) == design | {(0, "fixed"), (100, "fixed")}
    avg = {p: pooled[p] / nbytes[p] for p in pooled}
    assert avg[0] == avg[100] == 0
    for r in rows(root, "extended_guard/linear"):
        p = int(r["pct"])
        assert (nbytes[p], observed[p]) == (int(r["source_bytes"]), int(r["early_singleton_bytes"]))
        assert round(avg[p], 6) == Fraction(r["error_pp"])
    pooled_max = max((abs(avg[p]), p) for p in mid)
    run_max = max((abs(residual[k]), k) for k in design)
    assert (round(pooled_max[0], 6), pooled_max[1]) == (Fraction("0.049026"), 50)
    assert (round(run_max[0], 6), run_max[1]) == (Fraction("0.131312"), (50, "43"))
    print(
        f"Maximum absolute G2 singleton deviation at 50% expansion: "
        f"{float(pooled_max[0]):.6f} pp pooled, {float(run_max[0]):.6f} pp for seed 43."
    )


def exclusions(root):
    # The same question contributes one paired observation per direction.
    before, after = {}, {}
    settings = {"holdout_report": before, "holdout_issuer": after}
    for r in rows(root, "finqa_holdout/ranks"):
        if r["setting"] not in settings:
            continue
        store = settings[r["setting"]]
        k = r["source"], r["target"], int(r["index"])
        assert k not in store
        store[k] = (r["ref1"], r["ref1"] == r["aligned1"])
    ids = {k[-1] for k in before}
    assert len(ids) == 205 and before.keys() == after.keys() == {
        (s, t, i) for s, t in DIRECTIONS for i in ids
    }
    lost = {k for k in before if before[k][1] and not after[k][1]}
    gained = {k for k in before if not before[k][1] and after[k][1]}
    shifted = sum(before[k][0] != after[k][0] for k in before)
    assert all(sum(not agree for _, agree in v.values()) == 463 for v in (before, after))
    distinct = tuple(len({k[-1] for k in group}) for group in (lost, gained))
    assert (len(lost), len(gained), distinct, shifted) == (196, 196, (102, 117), 858)
    print(
        f"Report to issuer exclusion, {len(before):,} paired cases: {len(lost)} lost agreement "
        f"({distinct[0]} queries), {len(gained)} gained agreement ({distinct[1]} queries), "
        f"{shifted} changes to the reference top-ranked record."
    )


def source_pages(root):
    labels = {
        int(r["benchmark_row"]): int(r["page_position"])
        for r in rows(root, "page_retrieval/queries")
    }
    assert set(labels) == set(range(1024)) and set(labels.values()) == set(range(378))
    maps = defaultdict(dict)
    for r in rows(root, "page_retrieval/ranks"):
        k = r["source"], r["target"], int(r["benchmark_row"])
        arm = r["arm"]
        assert arm not in maps[k] and r["top1_tie"] == r["top10_tie"] == "0"
        rank = tuple(int(r[f"rank{i}"]) for i in range(1, 11))
        assert len(set(rank)) == 10 and 0 <= min(rank) <= max(rank) < 378
        maps[k][arm] = (rank, r["vector_sha256"])
    assert maps.keys() == {(s, t, i) for s, t in DIRECTIONS for i in labels}
    totals = Counter()
    for (_, _, i), methods in maps.items():
        assert methods["ref"] == methods["G2"] == methods["All564"]
        assert methods["per_id"] == methods["aligned"]
        ref, h = methods["ref"]
        alt, g = methods["per_id"]
        target = labels[i]
        x, y = ref[0] == target, alt[0] == target
        totals.update(
            vec=int(h != g),
            ref=int(x),
            per=int(y),
            ref10=int(target in ref),
            per10=int(target in alt),
        )
        if ref[0] != alt[0]:
            totals["changed"] += 1
            totals["lost" if x else "gained" if y else "both_wrong"] += 1
    assert totals == dict(
        vec=3368,
        ref=2098,
        per=1783,
        ref10=4302,
        per10=3930,
        changed=1476,
        lost=400,
        gained=85,
        both_wrong=991,
    )
    assert totals["lost"] - totals["gained"] == totals["ref"] - totals["per"] == 315
    print(
        f"Source-page retrieval, {len(maps):,} cases: {totals['changed']:,} changed winners, "
        f"{totals['lost']} lost hits, {totals['gained']} gained hits, "
        f"{totals['both_wrong']} changes between two incorrect pages."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled, without -O or -OO.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent)
    root = parser.parse_args().data.resolve()
    for test in (peaks, singleton_coverage, expansion, exclusions, source_pages):
        test(root)
    print("All claim checks passed.")
