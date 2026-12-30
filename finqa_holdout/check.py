"""Offline verification and paired issuer-cluster summaries using only the standard library."""

import argparse
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
from rerank import ARMS, HERE, NAMES, RANKS, SETTINGS, read, registry, save


def ranking(row, name):
    result = tuple(int(row[f"{name}{k}"]) for k in range(1, 11))
    assert len(set(result)) == 10
    return result


def run(root, check):
    pages, gal, query, page_at, blocked = registry(root)
    directions = [(s, t) for s in NAMES for t in NAMES if s != t]
    cases = [(s, t, i) for s, t in directions for i in query]
    old = {}
    for row in read(root / "retrieval/top10.csv"):
        if row["domain"] == "finqa":
            key = row["source"], row["target"], int(row["index"]), row["arm"]
            assert key not in old
            old[key] = (ranking(row, "ref"), ranking(row, "rank"))
    assert len(old) == 1230 * 3
    order = {}
    for row in read(HERE / "ranks.csv"):
        src, dst, i = row["source"], row["target"], int(row["index"])
        setting = row["setting"]
        key = setting, src, dst, i
        assert key not in order
        by_arm = {a: ranking(row, a) for a in RANKS}
        for a in RANKS:
            assert row[a + "_tie"] == "0"
            assert all(0 <= p < len(gal) and p not in blocked[setting, i] for p in by_arm[a])
        assert by_arm["G2"] == by_arm["ref"]
        assert by_arm["aligned"] == by_arm["per_id"]
        if setting == "original":
            for a in ARMS:
                assert old[src, dst, i, a] == (by_arm["ref"], by_arm[a])
        if setting == "mask_page":
            for a in RANKS:
                orig = old[src, dst, i, "G2" if a == "ref" else a][1]
                survivors = tuple(p for p in orig if p not in blocked[setting, i])
                assert by_arm[a][: len(survivors)] == survivors
        order[key] = by_arm
    assert set(order) == {(k, *c) for k in SETTINGS for c in cases}
    shared = []
    for level, name in ((3, "page"), (2, "report"), (1, "issuer")):
        qset = {pages[i][:level] for i in query}
        gset = {code[:level] for code in page_at.values()}
        same = [c for c in cases if pages[c[-1]][:level] in gset]

        def matched(c, k):
            return any(
                page_at.get(p, ())[:level] == pages[c[-1]][:level]
                for p in order[("original", *c)]["ref"][:k]
            )

        def changed(c):
            r = order[("original", *c)]
            return r["aligned"][0] != r["ref"][0]

        shared.append(
            [
                name,
                len(qset),
                len(gset),
                len(qset & gset),
                len(same) // 6,
                sum(code[:level] in qset for code in page_at.values()),
                sum(matched(c, 1) for c in cases),
                sum(matched(c, 10) for c in cases),
                len(same),
                sum(changed(c) for c in same),
                len(cases) - len(same),
                sum(changed(c) for c in cases if c not in same),
            ]
        )
    save(
        "exposure.csv",
        "level query_groups gallery_groups common_groups exposed_queries exposed_gallery_records "
        "ref_first_in_group ref_ten_include_group exposed_cases aligned_changes_exposed "
        "unexposed_cases aligned_changes_unexposed".split(),
        shared,
        check,
    )

    output = []
    issuer_cases = defaultdict(list)
    for c in cases:
        issuer_cases[pages[c[-1]][0]].append(c)
    y = {}
    for k in SETTINGS:
        sizes = [len(gal) - len(blocked[k, i]) for i in query]
        changed_native = sum(
            order[(k, *c)]["ref"][0] != order[("original", *c)]["ref"][0] for c in cases
        )
        for arm in ARMS:
            outcomes, shared_ten = [], []
            for c in cases:
                r = order[(k, *c)]
                outcomes.append(int(r[arm][0] != r["ref"][0]))
                shared_ten.append(len(set(r[arm]) & set(r["ref"])))
                if arm == "aligned":
                    y[(k, *c)] = outcomes[-1]
            n = len(cases)
            output.append(
                [
                    k,
                    arm,
                    len(query),
                    min(sizes),
                    max(sizes),
                    len(gal) if k == "mask_page" else sizes[0],
                    n,
                    changed_native,
                    sum(outcomes),
                    round(100 * sum(outcomes) / n, 6),
                    sum(shared_ten),
                    round(10 * sum(shared_ten) / n, 6),
                ]
            )
    save(
        "summary.csv",
        "setting arm queries min_candidates max_candidates idf_gallery cases "
        "changed_ref_first_vs_original top1_changes top1_pct shared_neighbors overlap_pct".split(),
        output,
        check,
    )

    pairs = []
    for left, right in [("original", k) for k in SETTINGS[1:]] + [
        ("holdout_report", "holdout_issuer")
    ]:
        table = Counter((y[(left, *c)], y[(right, *c)]) for c in cases)
        native = sum(order[(left, *c)]["ref"][0] != order[(right, *c)]["ref"][0] for c in cases)
        pairs.append(
            [left, right, len(cases), native, table[0, 0], table[0, 1], table[1, 0], table[1, 1]]
        )
    save(
        "paired.csv",
        "left right cases changed_native_first agree_both disagree_right_only "
        "disagree_left_only disagree_both".split(),
        pairs,
        check,
    )

    # Each draw keeps all observations in a sampled issuer, so sample sizes can vary.
    clusters = []
    for issuer, members in sorted(issuer_cases.items()):
        clusters.append((len(members), *[sum(y[(k, *c)] for c in members) for k in SETTINGS]))

    def rates(sample):
        n, *sums = map(sum, zip(*sample))
        return [100 * x / n for x in sums] + [100 * (x - sums[0]) / n for x in sums[1:]]

    stats = rates(clusters)
    rng = random.Random(197603)
    draws = [rates(rng.choices(clusters, k=len(clusters))) for _ in range(5000)]
    intervals = []
    metrics = [k + "_pct" for k in SETTINGS] + [k + "_minus_original_pp" for k in SETTINGS[1:]]
    for name, stat, distribution in zip(metrics, stats, zip(*draws)):
        bounds = statistics.quantiles(distribution, n=40, method="inclusive")
        intervals.append(
            [name, len(clusters), round(stat, 6), round(bounds[0], 6), round(bounds[-1], 6)]
        )
    save("intervals.csv", "aligned_metric issuer_groups estimate lo hi".split(), intervals, check)
    for row in shared + output[1::3] + intervals:
        print(*row)


if __name__ == "__main__":
    assert __debug__, "Enable assertions"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent, help="Root of Online Resource 2")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.data.resolve(), args.check)
