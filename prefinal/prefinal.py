"""Coverage with the final source-ID arrival excluded. Python 3.10+."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import io
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SUPPLEMENT_ROOT", HERE.parent))
sys.path.insert(0, str(ROOT / "extended_guard"))
import guard as g


def documents(filename):
    with (ROOT / "domain_study" / filename).open(encoding="utf-8") as f:
        return {(r["domain"], int(r["index"])): r for r in csv.DictReader(f)}


def independent_cuts(ids, table):
    """Compute the two lists separately from the reference implementation."""
    zero, two = [], []
    end = 0
    for j, token in enumerate(ids):
        part = table[token]
        if j:
            tail = table[ids[j - 1]][-1:]
            if tail.isalnum() and part[:1] == b" " and part[1:2].isalpha():
                zero.append((j, end))
            if (b"!" <= tail <= b"~" and part[:1] in b" \t\v\f") or (
                tail.isalnum() and part[:1] in b"\r\n"
            ):
                two.append((j, end))
        end += len(part)
    return zero, two, end


def evaluate(args):
    name, assets = args
    source = g.tokenizer(assets, name)
    table = g.byte_table(source)
    traits = g.classify(table)
    ref = {"G0": documents("documents.csv"), "G2": documents("g2_documents.csv")}
    tally = defaultdict(Counter)
    seen = set()
    # The same sample iterator, source model, encode options and IDs as in
    # extended_guard/guard.py. Include the entire unexpanded native arm.
    for group, index, text, _ in g.samples(assets):
        key = group, index
        g.require(key not in seen, "Repeated row key")
        seen.add(key)
        ids = source.encode(text, add_special_tokens=False).ids
        n = len(ids)
        g.require(n > 0, "Empty stream")
        a, _, b = g.find_cuts(ids, traits)
        x, y, size = independent_cuts(ids, table)
        g.require(a == x and b == y, "Independent cut lists disagree")
        for policy, cuts in (("G0", a), ("G2", b)):
            # A cut with j IDs on the left is revealed by arrival j+1.
            # Only a cut at j=n-1 can be first revealed on the final push.
            end = cuts[-1][1] if cuts else 0
            strict_n = len(cuts) - int(bool(cuts) and cuts[-1][0] == n - 1)
            strict = cuts[strict_n - 1][1] if strict_n else 0
            half = int(bool(cuts) and cuts[0][0] + 1 <= n // 2)
            row = ref[policy][key]
            for field, expected in (
                ("source_ids", n),
                ("source_bytes", size),
                ("cuts", len(cuts)),
                ("early_bytes", end),
            ):
                g.require(
                    int(row[name + "_" + field]) == expected, f"{policy}/{key}/{name}/{field}"
                )
            tally[policy, group].update(
                streams=1,
                source_ids=n,
                source_bytes=size,
                cuts=len(cuts),
                strict_cuts=strict_n,
                early_bytes=end,
                strict_bytes=strict,
                active=int(bool(cuts)),
                strict_active=int(strict_n > 0),
                first_by_half=half,
            )
    g.require(len(seen) == 5414 and all(seen == set(t) for t in ref.values()), "Record set")
    print(name, "verified", flush=True)
    return dict(tally)


def build(assets):
    g.require(g.tokenizers.__version__ == "0.22.2", "Tokenizer version")
    with ProcessPoolExecutor(max_workers=3) as pool:
        parts = list(pool.map(evaluate, [(name, assets) for name in g.NAMES]))
    counts = defaultdict(Counter)
    for part in parts:
        for (policy, group), values in part.items():
            for domain in ("all", group) if group == "stress" else ("all", "no_stress", group):
                counts[policy, domain].update(values)
    rows = []
    for policy in ("G0", "G2"):
        for group in ("all", "no_stress", "wiki", "gsm8k", "finqa", "code", "multi", "stress"):
            c = counts[policy, group]
            row = dict(guard=policy, group=group, **c)
            for num in ("early_bytes", "strict_bytes", "active", "strict_active", "first_by_half"):
                den = "source_bytes" if num.endswith("bytes") else "streams"
                row[num + "_pct"] = f"{100 * c[num] / c[den]:.6f}"
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    values = build(args.assets)
    out = io.StringIO()
    dest = HERE / "prefinal.csv"
    writer = csv.DictWriter(out, fieldnames=list(values[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(values)
    if args.check:
        g.require(dest.read_text(encoding="utf-8") == out.getvalue(), "Mismatch in prefinal.csv")
        print("Verified", dest.name)
    else:
        dest.write_bytes(out.getvalue().encode("utf-8"))
        print("Wrote", dest.name)
