"""Offline checks of report-page retrieval and paired issuer intervals. Standard library only."""

import argparse
import csv
import io
import itertools
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = ("gpt", "qwen", "tulu")
DIRECTIONS = tuple(itertools.permutations(SOURCES, 2))
ARMS = ("ref", "per_id", "aligned", "All564", "G2")
REPS = 5000
SEED = 197603


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(name, records, check):
    path = HERE / (name + ".csv")
    buff = io.StringIO()
    w = csv.DictWriter(buff, fieldnames=list(records[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    if check:
        if path.read_text(encoding="utf-8-sig") != buff.getvalue():
            raise ValueError(f"Different results for {name}.csv")
    else:
        path.write_bytes(buff.getvalue().encode())


def valid_digest(d):
    return len(d) == 64 and all(c in "0123456789abcdef" for c in d)


def validate(root, check):
    gallery, queries = read(HERE / "gallery.csv"), read(HERE / "queries.csv")
    mapping = read(root / "corpus/finqa_mapping.csv")
    assert len(queries) == len(mapping) == 1024
    assert len(gallery) == len({r["page_sha256"] for r in gallery}) == 378
    assert len({r["question_sha256"] for r in queries}) == 1024
    qbytes = [int(r["question_bytes"]) for r in queries]
    assert (min(qbytes), max(qbytes)) == (30, 252)
    pages = sorted({r["finqa_page"] for r in mapping})
    assert [r["finqa_page"] for r in gallery] == pages
    for i, row in enumerate(gallery):
        assert i == int(row["position"]) and int(row["page_bytes"]) > 0
        assert valid_digest(row["page_sha256"])
    labels, issuer = {}, {}
    for i, (r, m) in enumerate(zip(queries, mapping)):
        assert int(r["benchmark_row"]) == int(m["benchmark_row"]) == i
        assert r["record_sha256"] == m["text_sha256"] and valid_digest(r["question_sha256"])
        labels[i] = j = int(r["page_position"])
        assert 0 <= j < len(pages) and pages[j] == m["finqa_page"]
        assert r["lf_offset"] == gallery[j]["page_bytes"] and int(r["question_bytes"]) > 0
        issuer[i] = pages[j].split("/")[0]
    assert len(set(issuer.values())) == 100
    assert set(labels.values()) == set(range(378))
    ranking = {}
    for r in read(HERE / "ranks.csv"):
        k = (r["source"], r["target"], r["arm"], int(r["benchmark_row"]))
        assert k not in ranking
        pos = tuple(int(r["rank" + str(j)]) for j in range(1, 11))
        assert len(set(pos)) == 10 and min(pos) >= 0 and max(pos) < 378
        assert valid_digest(r["vector_sha256"])
        assert 0 <= int(r["cuts"]) < int(r["source_ids"]) and int(r["target_ids"]) > 0
        for key in ("vector_error", "feature_error", "top1_tie", "top10_tie"):
            assert r[key] in ("0", "1")
        ranking[k] = (pos, r)
    assert len(ranking) == 6 * 5 * 1024
    summaries = []
    clusters = defaultdict(Counter)
    for s, t in DIRECTIONS:
        for arm in ARMS:
            records = Counter()
            for i, page in labels.items():
                a, ref = ranking[s, t, "ref", i]
                b, alt = ranking[s, t, arm, i]
                assert ref["source_ids"] == alt["source_ids"]
                equal = ref["vector_sha256"] == alt["vector_sha256"]
                assert equal == (alt["vector_error"] == "0")
                if equal:
                    assert ref["target_ids"] == alt["target_ids"] and alt["feature_error"] == "0"
                if alt["feature_error"] == "0":
                    assert a == b
                if arm in ("G2", "All564"):
                    assert equal and alt["cuts"] == ranking[s, t, "G2", i][1]["cuts"]
                if arm in ("per_id", "aligned"):
                    assert int(alt["cuts"]) + 1 == int(alt["source_ids"])
                    assert alt["vector_sha256"] == ranking[s, t, "per_id", i][1]["vector_sha256"]
                x, y = a[0] == page, b[0] == page
                records.update(
                    cases=1,
                    top1=int(y),
                    top10=int(page in b),
                    changed_top1=int(a[0] != b[0]),
                    gained_top1=int(y and not x),
                    lost_top1=int(x and not y),
                    changed_wrong_to_wrong=int(not x and not y and a[0] != b[0]),
                    changed_top10=int(a != b),
                    vector_errors=int(alt["vector_error"]),
                    feature_errors=int(alt["feature_error"]),
                    top1_ties=int(alt["top1_tie"]),
                    top10_ties=int(alt["top10_tie"]),
                    cuts=int(alt["cuts"]),
                )
                if arm == "ref":
                    clusters[issuer[i]]["n"] += 1
                clusters[issuer[i]].update(
                    {
                        (arm, "top1"): int(y),
                        (arm, "top10"): int(page in b),
                        (arm, "changed_top1"): int(a[0] != b[0]),
                    }
                )
            summaries.append(dict(source=s, target=t, arm=arm, **records))
    counts = list(summaries[0])[3:]
    for arm in ARMS:
        sub = [r for r in summaries if r["arm"] == arm]
        summaries.append(
            dict(source="all", target="all", arm=arm, **{k: sum(r[k] for r in sub) for k in counts})
        )
    for r in summaries:
        assert r["changed_top1"] == r["gained_top1"] + r["lost_top1"] + r["changed_wrong_to_wrong"]
        baseline = next(
            x
            for x in summaries
            if x["source"] == r["source"] and x["target"] == r["target"] and x["arm"] == "ref"
        )
        assert r["top1"] == baseline["top1"] + r["gained_top1"] - r["lost_top1"]
        for f in ("top1", "top10", "changed_top1"):
            r[f + "_pct"] = round(100 * r[f] / r["cases"], 6)
        for f in ("top1", "top10"):
            r[f + "_delta_pp"] = round(100 * (r[f] - baseline[f]) / r["cases"], 6)
        if r["source"] == "all":
            observed = tuple(
                r[k]
                for k in (
                    "cases",
                    "vector_errors",
                    "changed_top1",
                    "gained_top1",
                    "lost_top1",
                    "changed_wrong_to_wrong",
                    "top1",
                    "top10",
                )
            )
            if r["arm"] in ("ref", "G2", "All564"):
                assert observed == (6144, 0, 0, 0, 0, 0, 2098, 4302)
            else:
                assert observed == (6144, 3368, 1476, 85, 400, 991, 1783, 3930)
            assert r["top1_ties"] == r["top10_ties"] == 0
    save("summary", summaries, check)
    intervals(clusters, check)


def intervals(clusters, check):
    metrics = ("top1_pct", "top10_pct", "changed_top1_pct", "top1_delta_pp", "top10_delta_pp")
    fields = ["n"] + [(arm, key) for arm in ARMS for key in ("top1", "top10", "changed_top1")]
    units = [tuple(clusters[k][f] for f in fields) for k in sorted(clusters)]
    assert len(units) == 100 and sum(x[0] for x in units) == 6144

    def scores(sample):
        n, *v = map(sum, zip(*sample))
        values = []
        for j in range(0, len(v), 3):
            values.extend(100 * x / n for x in (*v[j : j + 3], v[j] - v[0], v[j + 1] - v[1]))
        return values

    rng = random.Random(SEED)
    boot = [scores(rng.choices(units, k=len(units))) for _ in range(REPS)]
    output = []
    for (arm, name), point, obs in zip(itertools.product(ARMS, metrics), scores(units), zip(*boot)):
        q = statistics.quantiles(obs, n=40, method="inclusive")
        output.append(
            dict(
                arm=arm,
                metric=name,
                issuers=len(units),
                seed=SEED,
                replicates=REPS,
                estimate=round(point, 6),
                lo=round(q[0], 6),
                hi=round(q[-1], 6),
            )
        )
    save("intervals", output, check)
    print("Verified 378 pages, 1,024 queries, 6 directions and 5 methods.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent, help="Supplement root")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Accepted for compatibility. Checks are always read-only.",
    )
    validate(parser.parse_args().data.resolve(), True)
