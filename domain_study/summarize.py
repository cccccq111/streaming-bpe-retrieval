"""Aggregate derived counts and bootstrap matched document clusters. Standard library only."""

import argparse
import csv
import io
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = ("gpt", "qwen", "tulu")
DOMAINS = ("wiki", "gsm8k", "finqa", "code", "multi", "stress")
BINS = ("0", "(0,1]", "(1,10]", "(10,50]", "(50,100]")
REPS, SEED = 5000, 50917


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def write(name, rows, check):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: f"{x:.6f}" if type(x) is float else x for k, x in r.items()})
    path = HERE / name
    if check:
        require(path.read_text(encoding="utf-8") == stream.getvalue(), name + " differs")
    else:
        path.write_bytes(stream.getvalue().encode("utf-8"))


def bin_of(r):
    n, x = r["original_bytes"], r["nonascii_bytes"]
    require(0 <= x <= n and n > 0, "Invalid byte counts")
    return BINS[0 if not x else 1 if 100 * x <= n else 2 if 10 * x <= n else 3 if 2 * x <= n else 4]


def quantile(sorted_values, q):
    # Linear interpolation at zero-based index q * (n-1).
    index = q * (len(sorted_values) - 1)
    a, b = math.floor(index), math.ceil(index)
    return sorted_values[a] + (index - a) * (sorted_values[b] - sorted_values[a])


def read():
    with (HERE / "documents.csv").open(encoding="utf-8", newline="") as f:
        rows = [
            {k: x if k in ("domain", "corpus") else int(x) for k, x in row.items()}
            for row in csv.DictReader(f)
        ]
    require(len(rows) == len({r["repeat_of"] for r in rows}) == 5414, "Input record count")
    require({r["domain"] for r in rows} == set(DOMAINS), "Unexpected domains")
    for r in rows:
        r["bin"] = bin_of(r)
        active = [int(r[s + "_cuts"] > 0) for s in SOURCES]
        require(len(set(active)) == 1, "Source-specific activity differs")
        for s in SOURCES:
            require(
                0
                <= r[s + "_early_singleton_bytes"]
                <= r[s + "_early_bytes"]
                < r[s + "_source_bytes"],
                "Invalid early-release counts",
            )
            require(r[s + "_cuts"] <= r[s + "_opportunities"], "Pattern opportunity not found")
    return rows


def per_document(r, sources):
    b = sum(r[s + "_source_bytes"] for s in sources)
    e = sum(r[s + "_early_bytes"] for s in sources)
    u = sum(r[s + "_early_singleton_bytes"] for s in sources)
    active = int(r[sources[0] + "_cuts"] > 0)
    early = [r[s + "_early_bytes"] / r[s + "_source_bytes"] for s in sources]
    single = [r[s + "_early_singleton_bytes"] / r[s + "_source_bytes"] for s in sources]
    return b, e, u, active, sum(early) / len(sources), sum(single) / len(sources), *single


def descriptive(docs, sources, labels):
    x = [per_document(r, sources) for r in docs]
    b, e, u, active, mean_e, mean_u = [sum(c) for c in list(zip(*x))[:6]]
    n = len(docs)
    original = sum(r["original_bytes"] for r in docs)
    high = sum(r["nonascii_bytes"] for r in docs)
    possible = sum(r[s + "_opportunities"] for s in sources for r in docs)
    cuts = sum(r[s + "_cuts"] for s in sources for r in docs)
    out = dict(
        **labels,
        documents=n,
        active_documents=active,
        active_pct=100 * active / n,
        any_singleton_documents=sum(row[2] > 0 for row in x),
        original_bytes=original,
        original_nonascii_bytes=high,
        original_nonascii_pct=100 * high / original,
        active_original_bytes=sum(r["original_bytes"] for r in docs if r[sources[0] + "_cuts"]),
        source_bytes=b,
        early_bytes=e,
        singleton_bytes=u,
        early_byte_pct=100 * e / b,
        singleton_byte_pct=100 * u / b,
        early_doc_mean_pct=100 * mean_e / n,
        singleton_doc_mean_pct=100 * mean_u / n,
        pattern_occurrences=possible,
        cuts=cuts,
        patterns_per_1000_bytes=1000 * possible / b,
        admitted_given_pattern_pct=100 * cuts / possible if possible else "",
    )
    for key, j in [("early", 4), ("singleton", 5)]:
        vals = sorted(row[j] for row in x)
        for p in (10, 25, 50, 75, 90):
            out[f"{key}_doc_p{p}_pct"] = 100 * quantile(vals, p / 100)
    return out


METRICS = (
    "active_pct",
    "early_byte_pct",
    "singleton_byte_pct",
    "early_doc_mean_pct",
    "singleton_doc_mean_pct",
    "qwen_minus_gpt_singleton_doc_pp",
    "tulu_minus_gpt_singleton_doc_pp",
    "tulu_minus_qwen_singleton_doc_pp",
)


def estimates(n, b, e, u, active, mean_e, mean_u, gpt, qwen, tulu):
    return (
        100 * active / n,
        100 * e / b,
        100 * u / b,
        100 * mean_e / n,
        100 * mean_u / n,
        100 * (qwen - gpt) / n,
        100 * (tulu - gpt) / n,
        100 * (tulu - qwen) / n,
    )


def bootstrap(strata, rng):
    # Draw the original number of documents in each domain. The source-specific
    # measurements in a selected row always enter the same replicate together.
    draws = []
    uniform = rng.random
    for _ in range(REPS):
        b = e = u = active = 0
        mean_e = mean_u = gpt = qwen = tulu = 0.0
        for group in strata:
            n = len(group)
            for _ in range(n):
                x, y, z, a, f, g, one, two, three = group[int(uniform() * n)]
                b += x
                e += y
                u += z
                active += a
                mean_e += f
                mean_u += g
                gpt += one
                qwen += two
                tulu += three
        draws.append((b, e, u, active, mean_e, mean_u, gpt, qwen, tulu))
    return draws


def intervals(docs, draws, labels):
    n = len(docs)
    points = estimates(n, *(sum(c) for c in zip(*(per_document(r, SOURCES) for r in docs))))
    samples = [estimates(n, *x) for x in draws]
    for metric, point, col in zip(METRICS, points, zip(*samples)):
        q = sorted(col)
        yield dict(
            **labels,
            metric=metric,
            documents=n,
            replicates=REPS,
            point=point,
            lower_95=quantile(q, 0.025),
            upper_95=quantile(q, 0.975),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Compare to saved CSVs without writing"
    )
    args = parser.parse_args()
    rows = read()
    groups = [("all", "all", rows)]
    groups += [("domain", d, [r for r in rows if r["domain"] == d]) for d in DOMAINS]
    groups += [("nonascii_byte_pct", b, [r for r in rows if r["bin"] == b]) for b in BINS]
    summaries, profiles, composition = [], [], []
    for family, group, docs in groups:
        labels = dict(family=family, group=group)
        summaries.append(descriptive(docs, SOURCES, labels))
        for s in SOURCES:
            profiles.append(descriptive(docs, (s,), dict(**labels, source=s)))
    for d in DOMAINS:
        for b in BINS:
            members = [r for r in rows if r["domain"] == d and r["bin"] == b]
            profile = descriptive(members, SOURCES, {}) if members else {}
            fields = (
                "active_documents",
                "original_bytes",
                "source_bytes",
                "early_bytes",
                "singleton_bytes",
                "early_byte_pct",
                "singleton_byte_pct",
                "early_doc_mean_pct",
                "singleton_doc_mean_pct",
            )
            composition.append(
                dict(
                    domain=d,
                    nonascii_byte_pct=b,
                    documents=len(members),
                    **{
                        key: profile.get(key, 0 if not key.endswith("_pct") else "")
                        for key in fields
                    },
                )
            )
    with (HERE.parent / "extended_guard" / "summary.csv").open(encoding="utf8") as f:
        ref = [v for v in csv.DictReader(f) if v["guard"] == "G0" and v["dataset"] == "all"]
    for a, b in [
        ("cuts", "cuts"),
        ("source_bytes", "source_bytes"),
        ("early_bytes", "early_bytes"),
        ("singleton_bytes", "early_singleton_bytes"),
    ]:
        require(2 * summaries[0][a] == sum(int(x[b]) for x in ref), "Control totals disagree")
    write("coverage.csv", summaries, args.check)
    write("sources.csv", profiles, args.check)
    write("composition.csv", composition, args.check)

    rng = random.Random(SEED)
    domain_draws, uncertainty = [], []
    for family, group, docs in groups[1:]:
        strata = [[per_document(r, SOURCES) for r in docs if r["domain"] == d] for d in DOMAINS]
        draws = bootstrap([s for s in strata if s], rng)
        if family == "domain":
            domain_draws.append(draws)
        uncertainty.extend(intervals(docs, draws, dict(family=family, group=group)))
        print(group, len(docs), "complete", flush=True)
    # Combining independent domain replicates fixes the domain counts globally.
    combined = [tuple(sum(column) for column in zip(*parts)) for parts in zip(*domain_draws)]
    pooled = list(intervals(rows, combined, dict(family="all", group="all")))
    write("intervals.csv", pooled + uncertainty, args.check)
    for r in pooled:
        print(r["metric"], *(round(r[k], 4) for k in ("point", "lower_95", "upper_95")))


if __name__ == "__main__":
    main()
