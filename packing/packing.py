"""Visibility of U positions over all segmentations by raw source spellings."""

import argparse
import csv
import io
import re
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
U = re.compile(rb"[!-~][\t-\r ]")
EXTRA = re.compile(rb"[!-/:-@\x5b-\x60{-~][\r\n]")
SHAPE = re.compile(rb"[^\r\n]+[\r\n]+")
PAIRS = tuple(bytes((p, b)) for p in range(33, 127) if not bytes((p,)).isalnum() for b in (10, 13))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cuts(raw):
    # A cut is the zero-based position of the right byte.
    return tuple(m.start() + 1 for m in U.finditer(raw))


def build_index(words):
    # Index a word only at its first internal U. No two U pairs share a byte.
    index = defaultdict(lambda: defaultdict(dict))
    for word in words:
        positions = cuts(word)
        if positions:
            k = positions[0]
            index[word[k - 1 : k + 1]][k, len(word) - k][word] = positions
    return index


def occurrences(raw, matches, index):
    # Return (exclusive end, inclusive start, tuple of hidden byte offsets).
    for m in matches:
        k = m.start() + 1
        for (left, right), entries in index.get(m.group(), {}).items():
            a, b = k - left, k + right
            if a >= 0 and b <= len(raw):
                internal = entries.get(raw[a:b])
                if internal:
                    yield b, a, tuple(a + i for i in internal)


def ordered_packing(raw, intervals):
    """Prefix DP from Online Resource 1. [a, b) hides marks a < k < b."""
    n = len(raw)
    prefix = [0] * (n + 1)
    for k in cuts(raw):
        prefix[k] = 1
    for k in range(1, n + 1):
        prefix[k] += prefix[k - 1]
    buckets = [None] * (n + 1)
    for b, a, inside in intervals:
        weight = prefix[b - 1] - prefix[a]
        require(weight == len(inside), "Unexpected mark count within an interval")
        if buckets[b] is None:
            buckets[b] = []
        buckets[b].append((a, weight))
    best = [0] * (n + 1)
    for b in range(1, n + 1):
        opt = best[b - 1]
        if buckets[b] is not None:
            for a, weight in buckets[b]:
                opt = max(opt, best[a] + weight)
        best[b] = opt
    return best[n]


def packing(intervals):
    intervals.sort()
    ends = [b for b, a, internal in intervals]
    best = [0]
    for i, (b, a, internal) in enumerate(intervals):
        before = bisect_right(ends, a, 0, i)
        best.append(max(best[-1], best[before] + len(internal)))
    return best[-1]


def exhaustive(raw, words):
    # Independently enumerate segmentations, using no interval scheduler.
    # Permit every byte on its own, and only the listed longer spellings.
    offsets = frozenset(cuts(raw))
    visible = [set() for _ in range(len(raw) + 1)]
    visible[0].add(frozenset())
    for a in range(len(raw)):
        for word in (raw[a : a + 1], *words):
            if raw.startswith(word, a):
                b = a + len(word)
                for mask in visible[a]:
                    visible[b].add(mask | (offsets & {b}))
    return {offsets - mask for mask in visible[-1]}


def test(raw, words, independent):
    intervals = list(occurrences(raw, U.finditer(raw), build_index(words)))
    possible = {p for _, _, positions in intervals for p in positions}
    masks = exhaustive(raw, words)
    require(possible == set().union(*masks), "Single-cut test")
    require(
        ordered_packing(raw, intervals) == packing(intervals) == max(map(len, masks)),
        "Packing test",
    )
    subsets = {
        frozenset(mask) for n in range(len(possible) + 1) for mask in combinations(possible, n)
    }
    require((masks == subsets) == independent, "Independence test")
    return len(masks)


def self_test():
    # First case has conflicting witnesses. Second permits two cuts per word.
    test(b"!\n?\n", [b"!\n?", b"\n?\n"], False)
    test(b"!\n?\n", [b"!\n?\n"], False)
    test(b"!\n?\n", [b"!\n?", b"\n?\n", b"!\n", b"?\n"], True)


def inventory(name, table):
    require(len({w for w in table if len(w) == 1}) == 256, "Singletons")
    crossing = {}
    by_pair = Counter()
    bad_shape = multi = outside = 0
    for token_id, word in enumerate(table):
        pos = cuts(word)
        if not pos:
            continue
        bad_shape += SHAPE.fullmatch(word) is None
        multi += len(pos) != 1
        pairs = [word[k - 1 : k + 1] for k in pos]
        outside += any(p not in PAIRS for p in pairs)
        by_pair.update(set(pairs))
        crossing[token_id] = word
    require(not (bad_shape or multi or outside), "Inapplicable snapshot")
    if name == "gpt":
        require(not crossing, "GPT inventory changed")
    vocab = set(table)
    tests = masks = 0
    for raw in (b"!\n?\n", b"!\n!\n!\n", b"^\n ^\n", b"a b!\r\n.\n", b"!\r?\r"):
        short = [w for w in vocab if 1 < len(w) <= len(raw) and w in raw]
        masks += test(raw, short, True)
        tests += 1
    info = dict(
        source=name,
        ids=len(table),
        singleton_bytes=256,
        u_ids=len(crossing),
        multiple_u_ids=multi,
        non_extra_u_ids=outside,
        shape_failures=bad_shape,
        distinct_extra_pairs=len(by_pair),
        two_byte_extra_ids=sum(len(w) == 2 for w in crossing.values()),
        small_tests=tests,
        small_masks=masks,
    )
    return info, crossing, by_pair, vocab


def evaluate(name, src, table, crossing, by_pair, vocab, samples):
    index = build_index(crossing.values())
    internal = {i: cuts(w)[0] for i, w in crossing.items()}
    unique = {
        w[k - 1 : k + 1]: i
        for i, w in crossing.items()
        for k in (internal[i],)
        if by_pair[w[k - 1 : k + 1]] == 1
    }
    totals = defaultdict(Counter)
    pair_stats = defaultdict(Counter)
    for group, row, text, _ in samples:
        ids = src.encode(text, add_special_tokens=False).ids
        raw = b"".join(map(table.__getitem__, ids))
        require(
            src.decode(ids, skip_special_tokens=False).encode("utf-8") == raw,
            "Source decode differs from byte spellings",
        )
        # The inventory check rules out any internal U outside EXTRA.
        n_u = len(U.findall(raw))
        matches = list(EXTRA.finditer(raw))
        positions = {m.start() + 1: m.group() for m in matches}
        native_hidden = set()
        if positions:
            end = 0
            native_seams = set()
            for token in ids:
                if token in internal:
                    native_hidden.add(end + internal[token])
                end += len(table[token])
                if end in positions:
                    native_seams.add(end)
            require(native_seams == positions.keys() - native_hidden, "Native seams")
        intervals = list(occurrences(raw, matches, index))
        witness = {}
        for b, a, hidden in intervals:
            for k in hidden:
                witness.setdefault(k, (a, b))
        require(native_hidden <= witness.keys() <= positions.keys(), "Visibility")
        # Independently verify one simultaneous selection covering the union.
        prev = 0
        for a, b in sorted(witness.values()):
            require(prev <= a and raw[a:b] in vocab, "Conflicting witnesses")
            prev = b
        best = ordered_packing(raw, intervals)
        require(best == packing(intervals), "Disagreement between the two interval algorithms")
        conflict = len(witness) - best
        require(conflict == 0, "Contradicts inventory shape")
        common = n_u - len(positions)
        native = len(positions) - len(native_hidden)
        forced = len(positions) - len(witness)
        stats = dict(
            inputs=1,
            decoded_bytes=len(raw),
            native_ids=len(ids),
            u=n_u,
            common=common,
            extra=len(positions),
            native_visible_u=common + native,
            native_visible_extra=native,
            forced_visible_u=common + forced,
            forced_visible_extra=forced,
            individually_hideable=len(witness),
            matches=len(intervals),
            max_hidden=best,
            min_visible_u=n_u - best,
            min_visible_extra=len(positions) - best,
            conflict=conflict,
            native_excess=best - len(native_hidden),
            inputs_native_extra=int(native > 0),
            inputs_forced_extra=int(forced > 0),
        )
        for key in (group, "all"):
            totals[key].update(stats)
        for k, p in positions.items():
            pair_stats[p].update(
                occurrences=1,
                native_visible=int(k not in native_hidden),
                forced_visible=int(k not in witness),
                hideable=int(k in witness),
            )
            if k not in native_hidden:
                a, b = witness.get(k, (None, None))
                yield (
                    "native_visible",
                    dict(
                        source=name,
                        group=group,
                        row=row,
                        offset=k,
                        pair_hex=p.hex(),
                        forced=int(a is None),
                        witness_start=a,
                        witness_end=b,
                        witness_hex=raw[a:b].hex() if a is not None else "",
                    ),
                )
    require(totals["all"]["inputs"] == 5414, "Sample count")
    print(name, dict(totals["all"]), flush=True)
    for group in sorted(totals):
        yield "summary", dict(source=name, group=group, **totals[group])
    for p in PAIRS:
        values = pair_stats[p]
        yield (
            "pairs",
            dict(
                source=name,
                pair_hex=p.hex(),
                graphic_decimal=p[0],
                line="LF" if p[1] == 10 else "CR",
                crossing_ids=by_pair[p],
                sole_id=unique.get(p, ""),
                sole_hex=table[unique[p]].hex() if p in unique else "",
                two_byte_word=int(p in vocab),
                occurrences=values["occurrences"],
                native_visible=values["native_visible"],
                forced_visible=values["forced_visible"],
                hideable=values["hideable"],
            ),
        )


def save(name, rows, check):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = HERE / (name + ".csv")
    if check:
        require(path.read_text(encoding="utf-8") == out.getvalue(), "Mismatch " + name)
    else:
        path.write_bytes(out.getvalue().encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--guard-dir", type=Path, default=HERE.parent / "extended_guard")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.guard_dir.resolve()))
    from guard import byte_table, tokenizer, tokenizers, samples

    require(tokenizers.__version__ == "0.22.2", "Use tokenizers==0.22.2")
    require(len(PAIRS) == 64 and all(EXTRA.fullmatch(p) for p in PAIRS), "Pair set")
    self_test()
    output = defaultdict(list)
    for name in ("gpt", "qwen", "tulu"):
        src = tokenizer(args.assets, name)
        table = byte_table(src)
        info, crossing, by_pair, vocab = inventory(name, table)
        output["inventory"].append(info)
        if name != "gpt":
            for file, record in evaluate(
                name, src, table, crossing, by_pair, vocab, samples(args.assets)
            ):
                output[file].append(record)
    for file, rows in output.items():
        save(file, rows, args.check)
    print("CSV checks passed." if args.check else "CSV files written.")


if __name__ == "__main__":
    main()
