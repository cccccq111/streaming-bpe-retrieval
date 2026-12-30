"""Paired, domain-stratified coverage intervals for G2 versus G0."""

import argparse
import csv
from pathlib import Path
import random
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import DOMAINS, SOURCES, SEED, REPS, per_document, quantile, require, write

HERE = Path(__file__).resolve().parent
METRICS = (
    "active_pct",
    "early_byte_pct",
    "singleton_byte_pct",
    "early_doc_mean_pct",
    "singleton_doc_mean_pct",
)


def read(file):
    with file.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def documents(name):
    return [
        {k: x if k in ("corpus", "domain") else int(x) for k, x in row.items()}
        for row in read(HERE / name)
    ]


def validate(rows, guard):
    # Each source trace is repeated once per destination in the companion results.
    ref = HERE.parent / "extended_guard"

    def verify(r, docs, sources, factor):
        def total(k):
            return factor * sum(x[s + "_" + k] for x in docs for s in sources)

        for k in (
            "source_ids",
            "source_bytes",
            "cuts",
            "early_bytes",
            "early_singletons",
            "early_singleton_bytes",
        ):
            require(int(r[k]) == total(k), guard + " " + k)
        require(int(r["cases"]) == len(docs) * len(sources) * factor, "Cases")
        require(
            int(r["active"]) == factor * sum(x[s + "_cuts"] > 0 for x in docs for s in sources),
            "Active",
        )
        require(int(r["internal_seams"]) == total("source_ids") - int(r["cases"]), "Seams")

    def select(file):
        return [r for r in read(ref / file) if r["dataset"] == "all" and r["guard"] == guard]

    summary, strata = select("summary.csv"), select("strata.csv")
    require(len(summary) == 1 and len(strata) == 36, "Missing guard records")
    verify(summary[0], rows, SOURCES, 2)
    for r in strata:
        verify(r, [x for x in rows if x["domain"] == r["group"]], [r["source"]], 1)


def values(x, y):
    for r in (x, y):
        require(len({r[s + "_cuts"] > 0 for s in SOURCES}) == 1, "Activity varies by source")
    b, e, s, a, f, g = per_document(x, SOURCES)[:6]
    b2, u, v, c, h, i = per_document(y, SOURCES)[:6]
    require(b == b2 and e <= u and s <= v and a <= c, "Pairing or monotonicity error")
    return b, e, s, a, f, g, u, v, c, h, i


def scores(n, v):
    b, e, s, a, f, g, u, z, c, h, i = v
    return (
        100 * a / n,
        100 * e / b,
        100 * s / b,
        100 * f / n,
        100 * g / n,
        100 * c / n,
        100 * u / b,
        100 * z / b,
        100 * h / n,
        100 * i / n,
    )


def simulate(rows, rng):
    n, draw = len(rows), rng.random
    for _ in range(REPS):
        b = e = s = a = u = z = c = 0
        f = g = h = i = 0.0
        for _ in range(n):
            B, E, S, A, F, G, U, Z, C, H, I = rows[int(draw() * n)]
            b += B
            e += E
            s += S
            a += A
            f += F
            g += G
            u += U
            z += Z
            c += C
            h += H
            i += I
        yield b, e, s, a, f, g, u, z, c, h, i


def bounds(samples):
    a = sorted(samples)
    return quantile(a, 0.025), quantile(a, 0.975)


def main(check):
    a, b = documents("documents.csv"), documents("g2_documents.csv")
    validate(a, "G0")
    validate(b, "G2")
    by_domain = {d: [] for d in DOMAINS}
    for x, y in zip(a, b, strict=True):
        require(all(x[k] == y[k] for k in ("index", "domain", "corpus")), "Document match")
        by_domain[x["domain"]].append(values(x, y))
    rng = random.Random(SEED)
    draws = {d: list(simulate(rows, rng)) for d, rows in by_domain.items()}
    draws["all"] = [tuple(map(sum, zip(*v))) for v in zip(*draws.values())]
    by_domain["all"] = sum(by_domain.values(), [])
    results, profiles = [], []
    original = {(r["group"], r["metric"]): r for r in read(HERE / "intervals.csv")}
    for domain in ("all", *DOMAINS):
        rows = by_domain[domain]
        n = len(rows)
        points = scores(n, tuple(map(sum, zip(*rows))))
        profile = dict(
            domain=domain,
            documents=n,
            active=sum(r[8] for r in rows),
            source_bytes=sum(r[0] for r in rows),
            early_bytes=sum(r[6] for r in rows),
            singleton_bytes=sum(r[7] for r in rows),
        )
        for label, index in (("early", 9), ("singleton", 10)):
            v = sorted(r[index] for r in rows)
            for p in (10, 25, 50, 75, 90):
                profile[f"{label}_doc_p{p}_pct"] = 100 * quantile(v, p / 100)
        profiles.append(profile)
        columns = list(zip(*(scores(n, v) for v in draws[domain])))
        for j, key in enumerate(METRICS):
            x, y = columns[j], columns[j + 5]
            g0, g2 = points[j], points[j + 5]
            l0, h0 = bounds(x)
            l2, h2 = bounds(y)
            lo, hi = bounds(v - u for u, v in zip(x, y))
            ref = original[domain, key]
            require(
                all(
                    f"{v:.6f}" == ref[k]
                    for v, k in zip((g0, l0, h0), ("point", "lower_95", "upper_95"))
                ),
                "Original G0 bootstrap mismatch",
            )
            results.append(
                dict(
                    domain=domain,
                    documents=n,
                    metric=key,
                    replicates=REPS,
                    G0=g0,
                    G0_lo=l0,
                    G0_hi=h0,
                    G2=g2,
                    G2_lo=l2,
                    G2_hi=h2,
                    delta_pp=g2 - g0,
                    delta_lo=lo,
                    delta_hi=hi,
                )
            )
            if domain == "all":
                print(key, *(round(v, 4) for v in (g2, l2, h2, g2 - g0, lo, hi)))
    write("paired.csv", results, check)
    write("g2_profile.csv", profiles, check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    main(parser.parse_args().check)
