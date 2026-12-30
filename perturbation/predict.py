"""Predict the independent guard's early coverage under Bernoulli fragmentation."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
from resegment import HERE, ref, sample, write


def run(assets):
    docs = list(sample(assets))
    stats = Counter()
    for src in ref.NAMES:
        source = ref.tokenizer(assets, src)
        table = ref.byte_table(source)
        # The endpoint predicates are target-independent. Use the source
        # as an unused target and reconstruct the baseline cut offsets once.
        rule = ref.Probe(source, table, source)
        for _, text in docs:
            ids = source.encode(text, add_special_tokens=False).ids
            offset = start = singleton_bytes = first_byte = 0
            cuts = []
            for j, token in enumerate(ids):
                if j and rule.left[ids[j - 1]] and rule.right[token]:
                    cuts.append(offset)
                    if j == start + 1:
                        singleton_bytes += len(table[ids[start]])
                        first_byte += int(start == 0 and offset == 1)
                    start = j
                offset += len(table[token])
            # Two target directions share these same source-side quantities.
            stats.update(
                cases=2,
                source_bytes=2 * offset,
                cuts=2 * len(cuts),
                early_bytes=2 * (cuts[-1] if cuts else 0),
                early_singleton_bytes=2 * singleton_bytes,
                first=2 * first_byte,
            )
            for pct in (0, 25, 50, 75, 100):
                p = pct / 100
                # Last surviving cut distribution, evaluated by Horner's rule.
                acc = 0.0
                for x in cuts:
                    acc = x + p * acc
                stats["early", pct] += 2 * (1 - p) * acc
                stats["active", pct] += 2 * (1 - p ** len(cuts))
    with (HERE / "summary.csv").open(encoding="ascii") as stream:
        rows = list(csv.DictReader(stream))
    for field in ("cases", "source_bytes", "cuts", "early_bytes", "early_singleton_bytes"):
        ref.require(int(rows[0][field]) == stats[field], f"Baseline disagreement on {field}")
    predicted = []
    for row in rows:
        pct = int(row["pct"])
        q = 1 - pct / 100
        observed = int(row["cuts"]) / int(row["replicates"])
        total = stats["source_bytes"]
        first = stats["first"]
        expected = q * q * (stats["early_singleton_bytes"] - first) + q * first
        predicted.append(
            dict(
                pct=pct,
                baseline_first_byte_singletons=first,
                expected_cuts=f"{q * stats['cuts']:.3f}",
                observed_mean_cuts=f"{observed:.3f}",
                expected_active_pct=f"{100 * stats['active', pct] / stats['cases']:.6f}",
                observed_active_pct=row["cases_with_cut_pct"],
                expected_early_pct=f"{100 * stats['early', pct] / total:.6f}",
                observed_early_pct=row["early_bytes_pct"],
                expected_singleton_pct=f"{100 * expected / total:.6f}",
                observed_singleton_pct=row["early_singleton_bytes_pct"],
            )
        )
    print(dict((k, v) for k, v in stats.items() if isinstance(k, str)))
    return predicted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    ref.require(ref.tokenizers.__version__ == "0.22.2", "Requires tokenizers==0.22.2")
    write("predictions.csv", run(args.assets), args.check)
