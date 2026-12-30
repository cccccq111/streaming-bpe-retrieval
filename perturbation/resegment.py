"""Paired source-ID fragmentation experiment for the independent HF guard."""

import argparse
import csv
import hashlib
import io
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "probe"))
import probe as ref

SEEDS = (17, 43, 101)
PER_BIN = 12
CONDITIONS = [(0, None)] + [(p, s) for p in (25, 50, 75) for s in SEEDS] + [(100, None)]


def sample(assets):
    groups = defaultdict(list)
    for corpus in ref.CORPORA:
        for row, item in enumerate(json.loads(ref.asset(assets, corpus))):
            name = item["domain"] if corpus == "panel" else corpus
            text = item["text"] if corpus == "panel" else item
            groups[name].append((len(text.encode("utf-8")), row, text))
    ref.require(set(groups) == {"wiki", "gsm8k", "finqa", "code", "multi", "stress"}, "Strata")
    for group, data in groups.items():
        data.sort()
        for q in range(4):
            subset = data[q * len(data) // 4 : (q + 1) * len(data) // 4]
            subset.sort(key=lambda x: hashlib.sha256(f"20261229/{group}/{x[1]}".encode()).digest())
            ref.require(len(subset) >= PER_BIN, "Small stratum")
            for length, row, text in subset[:PER_BIN]:
                yield dict(group=group, quartile=q + 1, row=row, original_utf8_bytes=length), text


def variants(src, key, ids, table, single):
    # One uniform variate per eligible position. Reuse it at every threshold
    # and for both targets, so expansion is nested and paired.
    expanded = [[single[b] for b in table[i]] if len(table[i]) > 1 else None for i in ids]
    eligible = sum(x is not None for x in expanded)
    draws = {}
    for seed in SEEDS:
        rng = random.Random(f"{seed}/{src}/{key['group']}/{key['row']}")
        draws[seed] = [rng.random() if x else 1.0 for x in expanded]
    for pct, seed in CONDITIONS:
        out = []
        changed = 0
        for j, (i, part) in enumerate(zip(ids, expanded)):
            if part and (pct == 100 or (pct and draws[seed][j] < pct / 100)):
                out.extend(part)
                changed += 1
            else:
                out.append(i)
        yield pct, seed, out, eligible, changed


def check(assets, docs):
    models = {s: ref.tokenizer(assets, s) for s in ref.NAMES}
    for src, source in models.items():
        table = ref.byte_table(source)
        single = {s[0]: i for i, s in enumerate(table) if len(s) == 1}
        ref.require(len(single) == 256, "Missing byte IDs")
        probes = {t: ref.Probe(source, table, target) for t, target in models.items() if t != src}
        for k, (key, text) in enumerate(docs, 1):
            ids = source.encode(text, add_special_tokens=False).ids
            base = b"".join(map(table.__getitem__, ids))
            ref.require(base.decode() == source.decode(ids, skip_special_tokens=False), "Base")
            for pct, seed, seq, eligible, changed in variants(src, key, ids, table, single):
                ref.require(b"".join(map(table.__getitem__, seq)) == base, "Spelling changed")
                # Probe.run additionally checks the native source decoder for each sequence.
                for dst, guard in probes.items():
                    result = guard.run([seq], False)
                    # Bytes irrevocably released before the final flush, including longer spans.
                    # The right witness stays pending. At full expansion every ID has width one.
                    last = count = 0
                    for j in range(1, len(seq)):
                        if guard.left[seq[j - 1]] and guard.right[seq[j]]:
                            last = j
                            count += 1
                    released = sum(len(table[i]) for i in seq[:last])
                    ref.require(
                        count == result["cuts"]
                        and result.get("early_singleton_bytes", 0) <= released <= len(base),
                        "Inconsistent guard accounting",
                    )
                    totals = dict(
                        cases=1,
                        original_ids=len(ids),
                        eligible_ids=eligible,
                        expanded_ids=changed,
                        source_ids=len(seq),
                        source_bytes=len(base),
                        normalized_documents=int(base != text.encode()),
                        early_bytes=released,
                    )
                    for field in (
                        "internal_seams",
                        "split_scalar_seams",
                        "cases_with_split_scalar",
                        "per_id_errors",
                        "aligned_errors",
                        "guarded_errors",
                        "cuts",
                        "cases_with_cut",
                        "early_singletons",
                        "early_singleton_bytes",
                    ):
                        totals[field] = result.get(field, 0)
                    yield (
                        dict(
                            pct=pct,
                            seed=seed or "fixed",
                            source=src,
                            target=dst,
                            group=key["group"],
                        ),
                        totals,
                    )
            if k % 48 == 0:
                print(src, k, "/", len(docs), flush=True)


def write(name, rows, verify):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = HERE / name
    if verify:
        ref.require(path.read_text(encoding="utf-8") == buf.getvalue(), f"Mismatch {name}")
    else:
        path.write_bytes(buf.getvalue().encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    ref.require(ref.tokenizers.__version__ == "0.22.2", "Requires tokenizers==0.22.2")
    docs = list(sample(args.assets))
    cells, seeds, pooled = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for key, counts in check(args.assets, docs):
        cells[tuple(key.items())].update(counts)
        seeds[(key["pct"], key["seed"])].update(counts)
        pooled[key["pct"]].update(counts)
    summary = []
    for pct, counts in pooled.items():
        reps = 1 if pct in (0, 100) else len(SEEDS)
        ref.require(counts["cases"] == len(docs) * 6 * reps, "Incomplete experiment")
        rates = {}
        for field, denom in (
            ("per_id_errors", "cases"),
            ("aligned_errors", "cases"),
            ("guarded_errors", "cases"),
            ("cases_with_cut", "cases"),
            ("early_bytes", "source_bytes"),
            ("early_singleton_bytes", "source_bytes"),
            ("expanded_ids", "eligible_ids"),
        ):
            rates[field + "_pct"] = f"{100 * counts[field] / counts[denom]:.6f}"
        summary.append(dict(pct=pct, replicates=reps, **counts, **rates))
        print(pct, counts["cases"], rates)
    write("sample.csv", [key for key, text in docs], args.check)
    write("strata.csv", [dict(**dict(k), **v) for k, v in cells.items()], args.check)
    write("seeds.csv", [dict(pct=p, seed=s, **v) for (p, s), v in seeds.items()], args.check)
    write("summary.csv", summary, args.check)


if __name__ == "__main__":
    main()
