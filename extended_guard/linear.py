"""Predict and check G2 singleton coverage under paired ID fragmentation."""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
from guard import (
    HERE,
    NAMES,
    byte_table,
    cached_target,
    classify,
    compare,
    find_cuts,
    require,
    save,
    tokenizer,
    tokenizers,
)

PERTURB = HERE.parent / "perturbation"
sys.path.insert(0, str(PERTURB))
from resegment import sample, variants, SEEDS


def check(arg):
    src, assets = arg
    source = tokenizer(assets, src)
    targets = {dst: tokenizer(assets, dst) for dst in NAMES if dst != src}
    encode = {k: cached_target(t) for k, t in targets.items()}
    table = byte_table(source)
    single = {v[0]: i for i, v in enumerate(table) if len(v) == 1}
    traits = classify(table)
    totals = defaultdict(Counter)
    for key, text in sample(assets):
        ids = source.encode(text, add_special_tokens=False).ids
        raw = b"".join(map(table.__getitem__, ids))
        original = find_cuts(ids, traits)[2]
        offsets = [pos for j, pos in original]
        f = b = previous = 0
        for j, pos in original:
            if j == previous + 1:
                width = len(table[ids[previous]])
                b += width
                f += int(width == 1)
            previous = j
        for pct, seed, seq, eligible, changed in variants(src, key, ids, table, single):
            require(b"".join(map(table.__getitem__, seq)) == raw, "Source bytes changed")
            decoded = source.decode(seq, skip_special_tokens=False)
            require(decoded == raw.decode(), "Source decode changed")
            cuts = find_cuts(seq, traits)[2]
            require([pos for j, pos in cuts] == offsets, "G2 byte offsets changed")
            for dst, target in targets.items():
                gold = target.encode(decoded, add_special_tokens=False).ids
                result = compare(seq, raw, cuts, encode[dst], gold)
                size = result["early_singleton_bytes"]
                require(
                    f <= size <= b and (pct or size == b) and (pct != 100 or size == f),
                    "Singleton bound",
                )
                totals[pct, seed or "fixed"].update(
                    **result,
                    original_ids=len(ids),
                    eligible_ids=eligible,
                    expanded_ids=changed,
                    baseline_singleton_bytes=b,
                    one_byte_singleton_bytes=f,
                )
    print("G2 variants checked", src, flush=True)
    return dict(totals)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    require(tokenizers.__version__ == "0.22.2", "Requires tokenizers==0.22.2")
    totals, pooled = defaultdict(Counter), defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(check, [(s, args.assets) for s in NAMES]):
            for (pct, seed), row in result.items():
                totals[pct, seed].update(row)
                pooled[pct].update(row)
    with (PERTURB / "seeds.csv").open(encoding="ascii") as f:
        reference = {(int(r["pct"]), r["seed"]): r for r in csv.DictReader(f)}
    require(len(reference) == len(totals) == 11, "Scenario count")
    detail = []
    for (pct, seed), row in totals.items():
        base = reference[pct, str(seed)]
        for name in (
            "cases",
            "original_ids",
            "eligible_ids",
            "expanded_ids",
            "source_ids",
            "source_bytes",
            "internal_seams",
        ):
            require(int(base[name]) == row[name], "G0 and G2 inputs differ")
        detail.append(dict(pct=pct, seed=seed, **row))
    summary = []
    for pct, counts in pooled.items():
        n = 1 if pct in (0, 100) else len(SEEDS)
        f, b = counts["one_byte_singleton_bytes"], counts["baseline_singleton_bytes"]
        obs = counts["early_singleton_bytes"]
        pred = f + (1 - pct / 100) * (b - f)
        denominator = counts["source_bytes"]
        require(counts["cases"] == n * 1728, "Sample size")
        summary.append(
            dict(
                pct=pct,
                replicates=n,
                cases=counts["cases"],
                final_errors=counts["final_errors"],
                cuts=counts["cuts"],
                active=counts["active"],
                early_bytes=counts["early_bytes"],
                source_bytes=denominator,
                early_singletons=counts["early_singletons"],
                early_singleton_bytes=obs,
                baseline_B_per_replicate=b // n,
                fixed_F_per_replicate=f // n,
                expected_bytes_per_replicate=f"{pred / n:.3f}",
                mean_observed_bytes=f"{obs / n:.3f}",
                expected_pct=f"{100 * pred / denominator:.6f}",
                observed_pct=f"{100 * obs / denominator:.6f}",
                error_pp=f"{100 * (obs - pred) / denominator:.6f}",
            )
        )
    save("linear_seeds", detail, args.check)
    save("linear", summary, args.check)
    for row in summary:
        print(
            row["pct"],
            row["expected_pct"],
            row["observed_pct"],
            row["error_pp"],
            row["final_errors"],
        )


if __name__ == "__main__":
    main()
