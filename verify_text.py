"""Read-only checks of numerical claims outside the article tables. Python 3.10+.

Run python verify_text.py inside the extracted supplement, or pass its root
as a positional argument. Only the CSV records are needed. Expected values
below transcribe the manuscript. This checks arithmetic, distributions, ranks,
splits and resampling, without re-encoding text or recomputing cosine scores.
"""

import argparse
import csv
import hashlib
import itertools
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


SOURCES = ("gpt", "qwen", "tulu")
DIRECTIONS = tuple(itertools.permutations(SOURCES, 2))
SIZES = dict(wiki=2048, gsm8k=1024, finqa=1024, code=768, multi=320, stress=230)
REPS = 5000
ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index(name, *fields):
    rows = read(name)
    table = {tuple(r[f] for f in fields): r for r in rows}
    assert len(table) == len(rows), (name, "nonunique key", fields)
    return table


def totals(rows, *fields):
    return tuple(sum(int(r[f]) for r in rows) for f in fields)


def close(a, b):
    assert abs(float(a) - float(b)) < 0.00000051, (a, b)


def rounded(values, expected, places=2):
    got = tuple(round(x, places) for x in values)
    assert got == expected, (got, expected)


def bounds(values):
    assert len(values) == REPS
    q = statistics.quantiles(values, n=40, method="inclusive")
    return q[0], q[-1]


def digest(s):
    return hashlib.sha256(s.encode("ascii")).digest()


def contexts():
    edges = index("extended_guard/edges", "target", "region")
    assert len(edges) == 9
    for target, failures in zip(SOURCES, (0, 3185, 3199)):
        for region, n in (("G1", 62), ("G2_minus_G1", 438), ("vetoed_punctuation_line", 64)):
            item = edges[target, region]
            errors = failures if n == 64 else 0
            assert totals([item], "checks", "empty_tail", "vector_errors", "prefix_errors") == (
                8 * 13 * n,
                8 * n,
                errors,
                errors,
            )
    assert 8 * 13 * 500 * 3 == 156000 and 8 * 13 * 64 == 6656
    probe = [r for r in read("probe/probe") if r["workload"] != "synthetic"]
    assert len(probe) == 24
    n, split, per, scalar, without = totals(
        probe,
        "cases",
        "cases_with_split_scalar",
        "per_id_errors",
        "aligned_errors",
        "per_id_errors_without_splits",
    )
    assert (n, n - split, per, scalar, without) == (32484, 30372, 24827, 24432, 22715)
    print("Contexts and controls: 156,000 positive checks, 22,715/30,372 unsplit errors.")


def streams():
    tr = index("online/streams", "source", "group", "index")
    assert len(tr) == 16242
    assert Counter((s, d) for s, d, i in tr) == {
        (s, d): n for d, n in SIZES.items() for s in SOURCES
    }
    records = list(tr.values())
    count, size = totals(records, "ids", "bytes")
    assert (count, size) == (8763946, 30863103)
    hist = index("online/pending", "rule", "bytes")
    summary = index("online/arrival_summary", "rule")
    rules = ("G0", "G1", "G2", "All564")
    for r in records:
        for field in ("cuts", "early", "peak"):
            a = [int(r[field + "_" + g]) for g in rules]
            assert a == sorted(a, reverse=field == "peak")
    for name, expect in zip(
        rules, [(298, 1208, 9021), (130, 420, 6762), (43, 120, 6729), (34, 92, 6729)]
    ):
        h = sorted((int(v), int(x["arrivals"])) for (g, v), x in hist.items() if g == name)
        assert all(v > 0 and n > 0 for v, n in h)
        cumulative = list(itertools.accumulate(n for v, n in h))
        assert cumulative[-1] == count

        def quantile(p):
            return next(v for (v, n), c in zip(h, cumulative) if 100 * c >= p * count)

        assert (quantile(95), quantile(99), h[-1][0]) == expect
        assert h[-1][0] == max(int(r["peak_" + name]) for r in records)
        s = summary[name,]
        assert int(s["sum_bytes"]) == sum(v * n for v, n in h)
        for p in (50, 90, 95, 99):
            assert int(s["p" + str(p)]) == quantile(p)
    allpairs = index("online/all_pairs", "source", "target", "group")
    assert len(allpairs) == 36
    for (s, t, d), r in allpairs.items():
        assert (s, t) in DIRECTIONS
        group = [v for (x, g, i), v in tr.items() if x == s and g == d]
        extra = [int(a["cuts_All564"]) - int(a["cuts_G2"]) for a in group]
        assert totals([r], "cases", "extra_cuts", "exposed", "errors") == (
            SIZES[d],
            sum(extra),
            sum(bool(x) for x in extra),
            sum(bool(x) for x in extra) if s == "gpt" else 0,
        )
        assert totals([r], "early", "bytes") == totals(group, "early_All564", "bytes")
    for t in ("qwen", "tulu"):
        assert totals(
            [r for (s, a, d), r in allpairs.items() if s == "gpt" and t == a], "errors", "exposed"
        ) == (3159, 3159)
    n, err, extra, early = totals(allpairs.values(), "cases", "errors", "extra_cuts", "early")
    assert (n, err, extra) == (32484, 6318, 248534)
    rounded(
        (100 * err / n, 100 * (early / 2 - totals(records, "early_G2")[0]) / size), (19.45, 0.11)
    )
    guards = index("extended_guard/summary", "dataset", "guard")
    for g in rules[:3]:
        r = guards["all", g]
        assert totals([r], "cases", "final_errors", "source_bytes") == (32484, 0, 2 * size)
        assert int(r["early_bytes"]) == 2 * totals(records, "early_" + g)[0]
    strict = index("prefinal/prefinal", "guard", "group")
    for g, expected, pc in (("G0", 30000698, 97.21), ("G2", 30632419, 99.25)):
        groups = [strict[g, d] for d in SIZES]
        assert totals(groups, "streams", "source_ids", "source_bytes", "strict_bytes") == (
            len(records),
            count,
            size,
            expected,
        )
        assert all(int(r["strict_bytes"]) <= int(r["early_bytes"]) for r in groups)
        rounded((100 * expected / size,), (pc,))
    print("8,763,946 arrivals: P95 298/130/43/34, P99 1208/420/120/92.")
    return tr


def coverage(tr):
    a = index("domain_study/documents", "domain", "index")
    b = index("domain_study/g2_documents", "domain", "index")
    assert len(a) == len(b) == 5414 and a.keys() == b.keys()
    groups = {d: [] for d in SIZES}
    lengths = {d: [] for d in SIZES}
    for (d, i), old in a.items():
        lengths[d].append((int(old["original_bytes"]), int(i)))
        data = []
        for g, r in (("G0", old), ("G2", b[d, i])):
            sizes, early, single = [], [], []
            for s in SOURCES:
                stream = tr[s, d, i]
                n, x, y, c = totals(
                    [r],
                    *(
                        s + "_" + k
                        for k in ("source_bytes", "early_bytes", "early_singleton_bytes", "cuts")
                    ),
                )
                assert (n, x, c) == totals([stream], "bytes", "early_" + g, "cuts_" + g)
                assert 0 <= y <= x < n and bool(c) == bool(x)
                sizes.append(n)
                early.append(x)
                single.append(y)
            assert all(early) or not any(early)
            data.extend(
                (
                    sum(early),
                    sum(single),
                    int(all(early)),
                    sum(x / n for x, n in zip(early, sizes)) / 3,
                    sum(x / n for x, n in zip(single, sizes)) / 3,
                )
            )
        groups[d].append((sum(sizes), *data))
    assert all(len(groups[d]) == SIZES[d] for d in groups)
    assert sum(not r[8] for v in groups.values() for r in v) == 138
    assert sum(not r[8] for r in groups["stress"]) == 138
    assert statistics.median(r[9] for r in groups["stress"]) == 0

    def rates(n, sums):
        size = sums[0]
        return tuple(100 * v / den for v, den in zip(sums[1:], (size, size, n, n, n) * 2))

    # Repeat the matched document draws within each group, then pool the
    # raw counts across strata before dividing. Each record retains all sources.
    rng = random.Random(50917)
    pooled = [[0] * 11 for _ in range(REPS)]
    paired = index("domain_study/paired", "domain", "metric")
    point = {}
    for d in (*SIZES, "all"):
        obs = groups[d] if d != "all" else list(itertools.chain.from_iterable(groups.values()))
        n = len(obs)
        scores = rates(n, tuple(map(sum, zip(*obs))))
        point[d] = scores
        samples = []
        for rep in range(REPS):
            if d != "all":
                values = tuple(map(sum, zip(*rng.choices(obs, k=n))))
                pooled[rep] = list(map(sum, zip(pooled[rep], values)))
            else:
                values = pooled[rep]
            samples.append(rates(n, values))
        cols = list(zip(*samples))
        for j, metric in enumerate(
            (
                "early_byte_pct",
                "singleton_byte_pct",
                "active_pct",
                "early_doc_mean_pct",
                "singleton_doc_mean_pct",
            )
        ):
            row = paired[d, metric]
            assert int(row["replicates"]) == REPS and int(row["documents"]) == n
            for k, guard in ((j, "G0"), (j + 5, "G2")):
                close(scores[k], row[guard])
                for value, field in zip(bounds(cols[k]), ("_lo", "_hi")):
                    close(value, row[guard + field])
            delta = (
                scores[j + 5] - scores[j],
                *bounds([v - u for u, v in zip(cols[j], cols[j + 5])]),
            )
            for value, field in zip(delta, ("delta_pp", "delta_lo", "delta_hi")):
                close(value, row[field])
            if d == "all" and j in (0, 1, 3):
                rounded(
                    delta,
                    {0: (2.12, 1.87, 2.39), 1: (15.40, 15.14, 15.65), 3: (9.65, 9.10, 10.19)}[j],
                )
    p = point["all"]
    rounded((p[0], p[1], p[5], p[6], p[8]), (97.22, 36.72, 99.33, 52.12, 95.96))
    rounded((point["code"][5], point["wiki"][5], point["stress"][5]), (99.34, 99.60, 32.96))
    assert point["wiki"][6] - point["code"][6] > 63
    rounded(tuple(point["multi"][k] for k in (0, 5, 6)), (60.60, 97.55, 7.20))
    print("Coverage: 5,276 active documents and 138 inactive stress records.")
    print("5,000 paired resamples: pooled gains 2.12 and 15.40 pp, document gain 9.65 pp.")
    return lengths


def fragmentation(lengths):
    # Reconstruct the panels and length-stratified sample from the same row keys.
    panel = read("panel/manifest")
    assert Counter(x["source"] for x in panel) == dict(
        cpython=384, go=384, tldr2=320, generator=230
    )
    assert len({r["sha256"] for r in panel}) == 1318
    langs = Counter(x["relative_path"].split("/")[0] for x in panel if x["group"] == "multi")
    assert len(langs) == 8 and set(langs.values()) == {40}
    assert {x["relative_path"] for x in panel if x["group"] == "stress"} == {
        f"family-{a:02}/scale-{b:02}" for a in range(1, 11) for b in range(1, 24)
    }
    observed = read("perturbation/sample")
    actual = {
        (r["group"], int(r["quartile"]), int(r["row"]), int(r["original_utf8_bytes"]))
        for r in observed
    }
    expected = set()
    for domain, group in lengths.items():
        n = len(group)
        for q in range(4):
            part = sorted(group)[q * n // 4 : (q + 1) * n // 4]
            first = sorted(part, key=lambda v: digest(f"20261229/{domain}/{v[1]}"))[:12]
            expected.update((domain, q + 1, i, size) for size, i in first)
    assert len(observed) == len(actual) == 288 and actual == expected
    g0 = index("perturbation/seeds", "pct", "seed")
    g2 = index("extended_guard/linear_seeds", "pct", "seed")
    design = {(str(p), str(seed)) for p in (25, 50, 75) for seed in (17, 43, 101)}
    design |= {("0", "fixed"), ("100", "fixed")}
    assert g0.keys() == g2.keys() == design
    size = 3285312
    for k in design:
        a, b = g0[k], g2[k]
        assert all(
            a[f] == b[f]
            for f in (
                "source_ids",
                "original_ids",
                "eligible_ids",
                "expanded_ids",
                "cases",
                "source_bytes",
            )
        )
        assert totals([b], "cases", "source_bytes", "cuts", "early_bytes", "final_errors") == (
            1728,
            size,
            418224,
            3244500,
            0,
        )
        assert a["guarded_errors"] == "0"
    assert totals(g2.values(), "cases") == (19008,)
    for seed in ("17", "43", "101"):
        n = [int(g0[p, seed]["expanded_ids"]) for p in ("25", "50", "75")]
        assert 0 < n[0] < n[1] < n[2] < int(g0["100", "fixed"]["eligible_ids"])
    assert totals([g0["100", "fixed"]], "cuts", "early_bytes", "early_singleton_bytes") == (0, 0, 0)
    assert totals([g2["0", "fixed"], g2["100", "fixed"]], "early_singleton_bytes") == (
        1500820 + 420,
    )
    assert int(g2["100", "fixed"]["early_singleton_bytes"]) == 420
    rounded((100 * 1500820 / size, 100 * 420 / size), (45.683, 0.013), 3)
    g1 = [r for r in read("extended_guard/strata") if r["guard"] == "G1" and r["dataset"] != "all"]
    for subset in ("sample", "expanded"):
        assert totals(
            [r for r in g1 if r["dataset"] == subset], "cases", "cuts", "final_errors"
        ) == (1728, 311640, 0)
    offsets = {
        int(r["distance_from_last"]): int(r["sum_byte_offsets"])
        for r in read("perturbation/offsets")
    }
    assert set(offsets) == set(range(len(offsets)))
    pred = index("perturbation/predictions", "pct")
    lin = index("extended_guard/linear", "pct")
    deviations = []
    for p in (0, 25, 50, 75, 100):
        key = str(p)
        a = [r for (pct, _), r in g0.items() if pct == key]
        b = [r for (pct, _), r in g2.items() if pct == key]
        q = 1 - p / 100
        predicted = 100 * (420 + q * (1500820 - 420)) / size
        observed = 100 * totals(b, "early_singleton_bytes")[0] / (len(b) * size)
        close(predicted, lin[key,]["expected_pct"])
        close(observed, lin[key,]["observed_pct"])
        deviations.append(abs(predicted - observed))
        row = pred[key,]
        close(100 * (q * 24 + q * q * (1041910 - 24)) / size, row["expected_singleton_pct"])
        early = sum(v * (p / 100) ** j for j, v in offsets.items()) * q
        close(100 * early / size, row["expected_early_pct"])
        measured = tuple(
            100 * x / (len(a) * size) for x in totals(a, "early_bytes", "early_singleton_bytes")
        )
        close(measured[0], row["observed_early_pct"])
        close(measured[1], row["observed_singleton_pct"])
        if p == 75:
            rounded((predicted, observed), (11.430, 11.426), 3)
            rounded(measured, (92.58, 1.98))
    rounded((max(deviations[1:-1]),), (0.049,), 3)
    look = index("online/lookahead", "source", "segmentation")
    for k, delay in (("native", 0), ("expanded", 124989)):
        rows = [look[s, k] for s in SOURCES]
        assert totals(rows, "cuts", "delayed", "immediate", "source_bytes") == (
            124989,
            delay,
            124989 - delay,
            size // 2,
        )
    print("Fragmentation: 288 records, 11 conditions, G2 deviation at most 0.049 pp.")


def exposure(tr):
    cells = index("targets/cells", "left_hex", "right_hex")
    assert len(cells) == 564
    extra = [(c, line) for c in range(33, 127) if not chr(c).isalnum() for line in (10, 13)]
    coverage = index("targets/coverage", "source", "target", "group", "rule")
    expanded = index("online/expanded", "source", "target", "domain", "index")
    assert len(expanded) == 10828
    for s, t in (("qwen", "tulu"), ("tulu", "qwen")):
        observed = []
        absent = []
        for c, line in extra:
            row = cells[f"{c:02x}", f"{line:02x}"]
            vis, hid = totals([row], s + "_visible", s + "_hidden")
            if row[s + "_internal_positions"] == "0":
                absent.append((c, line))
                assert vis == hid == 0
            if vis + hid:
                observed.append((vis, hid))
        assert absent == [(ord(c), 13) for c in "<@^~"]
        assert len(observed) == 32 and tuple(map(sum, zip(*observed))) == (113, 123928)
        for rule, gain in (
            ("native500", 0),
            ("native504", 0),
            ("native564", 113),
            ("expanded564", 124041),
        ):
            part = [coverage[s, "gpt", d, rule] for d in SIZES]
            assert totals(part, "cases", "extra_cuts", "final_errors") == (5414, gain, 0)
            if rule.startswith("native"):
                assert totals(part, "extra_early_bytes") == (0,)
        counts = Counter()
        for (a, b, d, i), r in expanded.items():
            if (a, b) != (s, t):
                continue
            record = tr[s, d, i]
            assert totals([r], "g2_cuts", "native_cuts", "ids", "bytes") == totals(
                [record], "cuts_G2", "cuts_All564", "ids", "bytes"
            )
            assert r["g2_error"] == r["native_error"] == "0"
            hidden = int(r["expanded_cuts"]) - int(r["native_cuts"])
            assert hidden >= 0 and int(r["expanded_error"]) == int(hidden > 0)
            counts.update(
                n=1, hidden=hidden, exposed=int(hidden > 0), errors=int(r["expanded_error"])
            )
        assert counts == dict(n=5414, hidden=123928, exposed=3159, errors=3159)
    print("Exposure: 113 visible and 123,928 hidden per source; 6,318/10,828 expansion errors.")
    return expanded


def rank(r, field, n=4146):
    result = tuple(int(r[field + str(i)]) for i in range(1, 11))
    assert len(set(result)) == 10 and 0 <= min(result) <= max(result) < n
    return result


def rank_checks(prefix, lengths):
    gallery, queries = [], set()
    for d in list(SIZES)[: 3 if prefix else 5]:
        order = sorted(i for length, i in lengths[d])
        order.sort(key=lambda i: digest(f"PAA-retrieval-v1/{d}/{i}"))
        for pos, i in enumerate(order):
            if pos % 5:
                gallery.append((d, str(i)))
            else:
                queries.add((d, str(i)))
    path = "retrieval/" + prefix
    assert (len(gallery), len(queries)) == ((3276, 820) if prefix else (4146, 1038))
    assert [(int(r["position"]), r["group"], r["index"]) for r in read(path + "gallery")] == [
        (j, d, i) for j, (d, i) in enumerate(gallery)
    ]
    key = ("source", "target", "domain", "index", "arm")
    results = index(path + "queries", *key)
    if not prefix:
        queries |= {("question", i) for d, i in queries if d == "gsm8k"}
        results.update(index("retrieval/question_only", *key))
    ranks = index(path + "top10", *key)
    assert ranks.keys() == results.keys() and len(results) == 18 * len(queries)
    refs, outcomes = {}, {}
    for k, r in ranks.items():
        s, t, d, i, method = k
        assert (s, t) in DIRECTIONS and (d, i) in queries and method in ("per_id", "aligned", "G2")
        a, b = rank(r, "ref", len(gallery)), rank(r, "rank", len(gallery))
        assert refs.setdefault(k[:-1], a) == a
        changed, overlap = int(a[0] != b[0]), len(set(a).intersection(b))
        rec = results[k]
        assert totals([rec], "top1_changed", "overlap10", "ref_tie", "query_tie") == (
            changed,
            overlap,
            0,
            0,
        )
        wrong = int(rec["vector_error"])
        assert wrong in (0, 1) and (wrong or a == b)
        if method == "G2":
            assert not wrong and a == b
        outcomes[k] = (changed, overlap, wrong)
    return gallery, refs, outcomes


def retrieval(lengths, expanded):
    gallery, refs, result = rank_checks("", lengths)
    _, _, other = rank_checks("public_", lengths)
    assert sum(v[0] for k, v in other.items() if k[-1] == "aligned") == 789
    rounded((100 * 789 / 4920,), (16.04,))
    by_query = defaultdict(lambda: [0] * 4)
    paired = Counter()
    failures = preserved = full = short = 0
    question = Counter()
    for k in refs:
        s, t, d, i = k
        if d == "question":
            continue
        x, y, _ = result[k + ("per_id",)]
        u, v, wrong = result[k + ("aligned",)]
        paired[x, u] += 1
        failures += wrong
        preserved += wrong * (1 - u)
        doc = (d, int(i))
        by_query[doc] = [a + b for a, b in zip(by_query[doc], (x, u, y, v))]
        if d == "gsm8k":
            q = result[s, t, "question", i, "aligned"][0]
            full += u
            short += q
            question[int(i)] += u - q
    assert (len(by_query), failures, preserved, paired[1, 0], paired[0, 1]) == (
        1038,
        4815,
        3625,
        73,
        2,
    )
    assert (len(question), full, short) == (205, 318, 134)
    rng = random.Random(233907)
    q = [question[i] for i in sorted(question)]
    ci = bounds([100 * sum(rng.choices(q, k=205)) / 1230 for _ in range(REPS)])
    rounded(
        (100 * full / 1230, 100 * short / 1230, 100 * sum(q) / 1230, *ci),
        (25.85, 10.89, 14.96, 11.63, 18.13),
    )

    groups = defaultdict(list)
    for (d, i), v in sorted(by_query.items()):
        groups[d].append(v)

    def score(draw):
        x, y, a, b = map(sum, zip(*draw))
        return (100 * x / 6228, 100 * y / 6228, 100 * (x - y) / 6228, 10 * a / 6228, 10 * b / 6228)

    assert tuple(map(sum, zip(*by_query.values()))) == (1261, 1190, 49037, 49671)
    estimates = score(by_query.values())
    rounded(estimates, (20.25, 19.11, 1.14, 78.74, 79.75))
    rng = random.Random(67203)
    draws = [
        score(itertools.chain.from_iterable(rng.choices(g, k=len(g)) for g in groups.values()))
        for _ in range(REPS)
    ]
    intervals = index("retrieval/intervals", "metric")
    for j, name in enumerate(
        (
            "per_id_top1_pct",
            "aligned_top1_pct",
            "difference_pp",
            "per_id_overlap_pct",
            "aligned_overlap_pct",
        )
    ):
        ci = bounds([r[j] for r in draws])
        for v, k in zip((estimates[j], *ci), ("estimate", "lo", "hi")):
            close(v, intervals[name,][k])
        if j in (1, 2):
            rounded(ci, (17.85, 20.36) if j == 1 else (0.80, 1.49))

    for name, expected in (("all_pairs_search", 6228), ("expanded_search", 2076)):
        data = index("online/" + name, "source", "target", "domain", "index")
        assert len(data) == expected
        changes = Counter()
        for k, r in data.items():
            assert k[2] != "question"
            a, b = refs[k], rank(r, "rank")
            assert totals([r], "top1_changed", "ordered_changed", "overlap10") == (
                int(a[0] != b[0]),
                int(a != b),
                len(set(a) & set(b)),
            )
            if r["vector_error"] == "0":
                assert a == b
            if a[0] != b[0]:
                changes[k[:2]] += 1
            if name == "expanded_search":
                assert r["vector_error"] == expanded[k]["expanded_error"]
        assert totals(data.values(), "vector_error", "top1_changed", "ordered_changed") == (
            1256,
            165,
            1069,
        )
        assert changes == (
            {("gpt", "qwen"): 85, ("gpt", "tulu"): 80}
            if expected == 6228
            else {("qwen", "tulu"): 80, ("tulu", "qwen"): 85}
        )
    print("Rankings: 1,261 vs 1,190 first changes, 73 restored and 2 displaced.")
    print("Paired decrease: 1.14 pp overall, 14.96 pp after removing GSM8K solutions.")
    return gallery, refs, result


def finqa(gallery, refs, result):
    pages = {
        r["benchmark_row"]: tuple(r["finqa_page"].split("/")) for r in read("corpus/finqa_mapping")
    }
    assert len(pages) == 1024 and len(set(pages.values())) == 378
    keys = [k for k in refs if k[2] == "finqa"]
    queries = {k[3] for k in keys}
    assert (len(keys), len(queries)) == (1230, 205)
    places = {j: pages[i] for j, (d, i) in enumerate(gallery) if d == "finqa"}
    shared = {i for i in queries if pages[i] in places.values()}
    assert len(shared) == 172 and sum(places.get(refs[k][0]) == pages[k[3]] for k in keys) == 1032
    settings = ("original", "mask_page", "holdout_report", "holdout_issuer")
    blocked = {}
    for setting, n in zip(settings, (0, 3, 2, 1)):
        seen = {pages[i][:n] for i in queries}
        for i in queries:
            exclude = {pages[i]} if n == 3 else seen
            blocked[setting, i] = {j for j, p in places.items() if n and p[:n] in exclude}
    records = index("finqa_holdout/ranks", "setting", "source", "target", "index")
    assert len(records) == 4920
    clusters = defaultdict(lambda: [0] * 5)
    switches = Counter()
    changed = 0
    for k in keys:
        s, t, _, i = k
        issuer = pages[i][0]
        counts = clusters[issuer]
        counts[0] += 1
        errors, best = [], []
        for j, setting in enumerate(settings):
            r = records[setting, s, t, i]
            a, b = rank(r, "ref"), rank(r, "aligned")
            assert a == rank(r, "G2") and b == rank(r, "per_id")
            assert not set(a + b).intersection(blocked[setting, i])
            errors.append(int(a[0] != b[0]))
            best.append(a[0])
            counts[j + 1] += errors[-1]
            if j == 0:
                assert a == refs[k] and errors[0] == result[k + ("aligned",)][0]
        switches[tuple(errors[-2:])] += 1
        changed += int(best[-2] != best[-1])
    assert (switches[0, 1], switches[1, 0], changed) == (196, 196, 858)
    units = [clusters[x] for x in sorted(clusters)]
    assert len(units) == 70 and tuple(map(sum, zip(*units))) == (1230, 222, 452, 463, 463)

    def rates(draw):
        n, *counts = map(sum, zip(*draw))
        return [100 * x / n for x in counts] + [100 * (x - counts[0]) / n for x in counts[1:]]

    rng = random.Random(197603)
    samples = [rates(rng.choices(units, k=70)) for _ in range(REPS)]
    estimates = rates(units)
    rounded(
        (estimates[0], estimates[1], estimates[4], *bounds([x[4] for x in samples])),
        (18.05, 36.75, 18.70, 14.36, 22.82),
    )
    table = index("finqa_holdout/intervals", "aligned_metric")
    metrics = [s + "_pct" for s in settings] + [s + "_minus_original_pp" for s in settings[1:]]
    for metric, x, draw in zip(metrics, estimates, zip(*samples)):
        for v, key in zip((x, *bounds(draw)), ("estimate", "lo", "hi")):
            close(v, table[metric,][key])
    print(
        "FinQA: 172 queries sharing a page with the gallery, 1,032 matched cases, 70 issuer clusters."
    )
    print("Page exclusion: +18.70 pp (14.36 to 22.82). Report vs issuer switches: 196 each way.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O or -OO. Assertions perform the checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT)
    ROOT = parser.parse_args().root.resolve()
    contexts()
    traces = streams()
    exposed = exposure(traces)
    lengths = coverage(traces)
    fragmentation(lengths)
    finqa(*retrieval(lengths, exposed))
    print("All numerical checks passed.")
