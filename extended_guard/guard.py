"""Ablate three endpoint guards on native and fully fragmented HF streams."""

import argparse
import csv
import hashlib
import io
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import tokenizers

HERE = Path(__file__).resolve().parent
H = b"\t\v\f "
J = b"\r\n"
GUARDS = ("G0", "G1", "G2")
NAMES = ("gpt", "qwen", "tulu")
CORPORA = ("wiki", "gsm8k", "finqa", "panel")
HASHES = {
    "gpt": "c516111490f1b58a3a3d7ade16ed83b353c1461019744f40ca69f04af0ac3f90",
    "qwen": "42be216ffd749e945f200539249ebdbc7148fb4089e1b4d34b5cf44ea82ca434",
    "tulu": "89aae1b26b7e2950492e4336db4021bdea0b95f1e19f784ad58f2d2900efce91",
    "wiki": "aa35fae1521b2f7561009c106cc1b9b3d5d76e8bb3c9b4d87cca763b47ea4abe",
    "gsm8k": "c60e8ffffcf80bc639d43745c9cf9da4eab2789b791246d35b7f866fd79806eb",
    "finqa": "0c70b7d6e6dad332e7879e6d282362a8070f0ba93159532791d39b757c831aaa",
    "panel": "661711d34f2b0f9b6d46ce824764174926cdf1e5827f54a39d93f93fe2c3a465",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def asset(root, key):
    raw = (root / (key + ".json")).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == HASHES[key], f"Wrong asset: {key}")
    return raw


def tokenizer(root, key):
    raw = asset(root, key)
    for lit in json.loads(raw)["added_tokens"]:
        require(
            all(33 <= ord(c) <= 126 for c in lit["content"])
            and not lit["lstrip"]
            and not lit["rstrip"]
            and not lit["single_word"],
            "Literal policy outside the guard",
        )
    return tokenizers.Tokenizer.from_str(raw.decode("utf-8"))


def byte_table(tok):
    # Invert the ByteLevel alphabet. All added tokens in these snapshots are ASCII.
    plain = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    escapes = iter(range(256, 512))
    reverse = {chr(i if i in plain else next(escapes)): i for i in range(256)}
    table = [None] * tok.get_vocab_size(with_added_tokens=True)
    for symbol, i in tok.get_vocab(with_added_tokens=True).items():
        table[i] = bytes(reverse[c] for c in symbol)
    require(all(table), "Unexpected empty spelling")
    return table


def samples(assets):
    # Same positional sample as the controlled fragmentation study. Rows
    # index the original file, including global mixed-panel row numbers.
    groups = defaultdict(list)
    for corpus in CORPORA:
        for row, data in enumerate(json.loads(asset(assets, corpus))):
            name = data["domain"] if corpus == "panel" else corpus
            text = data["text"] if corpus == "panel" else data
            groups[name].append((len(text.encode("utf-8")), row, text))
    for group, records in groups.items():
        records.sort()
        selected = set()
        for q in range(4):
            sub = records[q * len(records) // 4 : (q + 1) * len(records) // 4]
            sub.sort(key=lambda t: hashlib.sha256(f"20261229/{group}/{t[1]}".encode()).digest())
            selected.update(row for size, row, text in sub[:12])
        require(len(selected) == 48, "Sample size")
        for length, row, text in records:
            yield group, row, text, row in selected


def classify(table):
    # Both booleans in the left pair describe the final raw byte.
    alnum = [s[-1:].isalnum() for s in table]
    graphic = [33 <= s[-1] <= 126 for s in table]
    initial = [s[0] for s in table]
    word = [s[:1] == b" " and s[1:2].isalpha() for s in table]
    length = list(map(len, table))
    return alnum, graphic, initial, word, length


def find_cuts(ids, traits):
    # Record (number of source IDs on the left, byte offset). The new ID is
    # already present at the decision but stays in the pending span.
    alnum, graphic, initial, word, length = traits
    g0, g1, g2 = [], [], []
    end = 0
    prev = -1
    for j, current in enumerate(ids):
        first = initial[current]
        if j and graphic[prev] and (first in H or (alnum[prev] and first in J)):
            cut = j, end
            g2.append(cut)
            if alnum[prev] and first == 32:
                g1.append(cut)
                if word[current]:
                    g0.append(cut)
        end += length[current]
        prev = current
    return g0, g1, g2


def cached_target(target):
    @lru_cache(maxsize=65536)
    def short(raw):
        return tuple(target.encode(raw.decode("utf-8"), add_special_tokens=False).ids)

    def fragment(raw):
        if len(raw) <= 96:
            return short(raw)
        return target.encode(raw.decode("utf-8"), add_special_tokens=False).ids

    return fragment


def compare(ids, raw, cuts, encode, gold):
    result = []
    start = index = hits = hit_bytes = 0
    for j, stop in cuts:
        result.extend(encode(raw[start:stop]))
        if j == index + 1:
            hits += 1
            hit_bytes += stop - start
        index, start = j, stop
    result.extend(encode(raw[start:]))
    return dict(
        cases=1,
        source_bytes=len(raw),
        source_ids=len(ids),
        internal_seams=len(ids) - 1,
        cuts=len(cuts),
        active=int(bool(cuts)),
        early_bytes=start,
        early_singletons=hits,
        early_singleton_bytes=hit_bytes,
        final_errors=int(result != gold),
    )


def evaluate(arg):
    src, assets = arg
    source = tokenizer(assets, src)
    table = byte_table(source)
    traits = classify(table)
    single = {s[0]: i for i, s in enumerate(table) if len(s) == 1}
    require(len(single) == 256, "Byte alphabet")
    targets = {k: tokenizer(assets, k) for k in NAMES if k != src}
    encode = {k: cached_target(t) for k, t in targets.items()}
    rows = defaultdict(Counter)
    pairing = defaultdict(Counter)
    group_prev = None
    for group, row, text, selected in samples(assets):
        if group_prev != group:
            print(src, group, flush=True)
            group_prev = group
        ids = source.encode(text, add_special_tokens=False).ids
        raw = b"".join(map(table.__getitem__, ids))
        decoded = source.decode(ids, skip_special_tokens=False)
        require(raw.decode("utf-8") == decoded, "Base decoding")
        gold = {k: t.encode(decoded, add_special_tokens=False).ids for k, t in targets.items()}
        base = find_cuts(ids, traits)
        for guard, cuts in zip(GUARDS, base, strict=True):
            for dst in targets:
                cs = compare(ids, raw, cuts, encode[dst], gold[dst])
                rows["all", src, dst, group, guard].update(cs)
                if selected:
                    rows["sample", src, dst, group, guard].update(cs)
        if not selected:
            continue
        expanded = list(map(single.__getitem__, raw))
        require(source.decode(expanded, skip_special_tokens=False) == decoded, "Expanded decoding")
        for guard, old, cuts in zip(GUARDS, base, find_cuts(expanded, traits), strict=True):
            # Check persistence by byte position independently of numbering.
            initial = {pos for j, pos in old}
            current = {pos for j, pos in cuts}
            lost = initial - current
            if guard != "G0":
                require(not lost, "A byte-local cut disappeared")
            pairing[src, group, guard].update(
                cases=1,
                original=len(initial),
                expanded=len(current),
                lost=len(lost),
                added=len(current - initial),
                reduced_coverage=int(max(initial, default=0) > max(current, default=0)),
            )
            for dst in targets:
                cs = compare(expanded, raw, cuts, encode[dst], gold[dst])
                rows["expanded", src, dst, group, guard].update(cs)
    return dict(rows), dict(pairing)


def save(name, table, check):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    dest = HERE / (name + ".csv")
    if check:
        require(dest.read_text(encoding="utf-8") == out.getvalue(), "Mismatch " + name)
    else:
        dest.write_bytes(out.getvalue().encode("utf-8"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    require(tokenizers.__version__ == "0.22.2", "Requires tokenizers==0.22.2")
    cells, pairs = [], []
    totals = defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for rows, pair in pool.map(evaluate, [(k, a.assets) for k in NAMES]):
            for (dataset, s, t, group, guard), stats in rows.items():
                cells.append(
                    dict(dataset=dataset, source=s, target=t, group=group, guard=guard, **stats)
                )
                totals[dataset, guard].update(stats)
            for (s, group, guard), stats in pair.items():
                pairs.append(dict(source=s, group=group, guard=guard, **stats))
    summary = []
    for ds, n in [("all", 5414), ("sample", 288), ("expanded", 288)]:
        for g in GUARDS:
            stats = totals[ds, g]
            require(stats["cases"] == 6 * n, "Wrong number of cases")
            rates = {
                field + "_pct": f"{100 * stats[field] / stats[denom]:.6f}"
                for field, denom in [
                    ("cuts", "internal_seams"),
                    ("active", "cases"),
                    ("early_bytes", "source_bytes"),
                    ("early_singleton_bytes", "source_bytes"),
                ]
            }
            print(ds, g, stats["cuts"], stats["final_errors"], rates)
            summary.append(dict(dataset=ds, guard=g, **stats, **rates))
    save("summary", summary, a.check)
    save("strata", cells, a.check)
    save("persistence", pairs, a.check)


if __name__ == "__main__":
    main()
