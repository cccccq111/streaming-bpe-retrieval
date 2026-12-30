"""Classify target-specific restart sets and measure visibility on GPT-2 conversions."""

import argparse
from collections import Counter, defaultdict
import csv
import io
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
# Both sides of a candidate pair come from disjoint ASCII classes.
PATTERN = re.compile(rb"[\x21-\x7e][\x09-\x0d\x20]")
CELLS = {bytes([a, b]) for a in range(33, 127) for b in (9, 10, 11, 12, 13, 32)}
COMMON = {pair for pair in CELLS if pair[:1].isalnum() or pair[1] in (9, 11, 12, 32)}
EXTRA = CELLS - COMMON
SOURCES = ("qwen", "tulu")


def save(name, rows, check):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path = HERE / (name + ".csv")
    if check:
        g.require(path.read_text(encoding="ascii") == f.getvalue(), f"Mismatch in {name}.csv")
    else:
        path.write_bytes(f.getvalue().encode("ascii"))
    print(("Verified" if check else "Wrote"), path.name, flush=True)


def scan(models, tables, assets):
    """The positive sets are analytical inputs. Check all negative witnesses."""
    g.require(len(CELLS) == 564 and len(COMMON) == 500, "Alphabet size")
    negative = defaultdict(set)
    for row in edges.witnesses(assets):
        pair = bytes.fromhex(row["left_hex"] + row["first_right_hex"])
        negative[row["target"]].add(pair)
    g.require(all(negative[k] == EXTRA for k in SOURCES), "Obstruction set")
    safe = {"gpt": CELLS, "qwen": COMMON, "tulu": COMMON}
    counts, examples, units = {}, {}, {}
    for name in models:
        table = tables[name]
        units[name] = {s[0]: i for i, s in enumerate(table) if len(s) == 1}
        g.require(len(units[name]) == 256, "Full byte alphabet needed for necessity")
        counts[name], examples[name] = Counter(), {}
        for i, spelling in enumerate(table):
            for m in PATTERN.finditer(spelling):
                pair = m.group()
                counts[name][pair] += 1
                examples[name].setdefault(pair, (i, m.start() + 1))
        for pair, (i, offset) in examples[name].items():
            # Compare an intact single ID (no internal boundary) with its
            # expansion. Both sequences have exactly the same raw spelling.
            raw = table[i]
            byte_ids = [units[name][b] for b in raw]
            rebuilt = b"".join(table[j] for j in byte_ids)
            g.require(
                rebuilt == raw and rebuilt[offset - 1 : offset + 1] == pair, "Internal witness"
            )
    hidden = set().union(*(set(v) for v in counts.values()))
    invariant = CELLS - hidden
    g.require(COMMON <= invariant, "G2 hidden in at least one source")
    g.require(invariant - COMMON == {bytes((a, 13)) for a in b"<@^~"}, "Four extra cells")
    classes = []
    for src in (*g.NAMES, "all"):
        seen = hidden if src == "all" else set(counts[src])
        for dst in (*g.NAMES, "common"):
            admitted = COMMON if dst == "common" else safe[dst]
            classes.append(
                dict(
                    source=src,
                    target=dst,
                    candidate_cells=len(CELLS),
                    restart_cells=len(admitted),
                    internal_cells=len(seen),
                    restart_internal_cells=len(seen & admitted),
                    invariant_restart_cells=len(admitted - seen),
                )
            )
    return counts, examples, units, invariant, classes


def measure(assets, models, tables, units, invariant):
    baseline = {}
    with (g.HERE / "strata.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["dataset"] == "all" and row["target"] == "gpt" and row["guard"] == "G2":
                baseline[row["source"], row["group"]] = row
    target = models["gpt"]
    encode = g.cached_target(target)
    totals = defaultdict(Counter)
    occurrences = defaultdict(Counter)
    summaries = defaultdict(Counter)
    for src in SOURCES:
        source, table = models[src], tables[src]
        traits = g.classify(table)
        first = [part[0] for part in table]
        last = [part[-1] for part in table]
        width = [len(part) for part in table]
        for group, row, text, _ in g.samples(assets):
            ids = source.encode(text, add_special_tokens=False).ids
            raw = b"".join(table[i] for i in ids)
            decoded = source.decode(ids, skip_special_tokens=False)
            g.require(raw.decode("utf-8") == decoded, "Source decoding")
            gold = target.encode(decoded, add_special_tokens=False).ids
            expanded = [units[src][b] for b in raw]
            g.require(source.decode(expanded, skip_special_tokens=False) == decoded, "Expansion")
            seams, pos = {}, 0
            for j, i in enumerate(ids):
                if j and 33 <= last[ids[j - 1]] <= 126 and first[i] in (9, 10, 11, 12, 13, 32):
                    seams[pos] = j
                pos += width[i]
            c500, c504, c564, all_bytes = [], [], [], []
            delta = Counter(
                records=1, extra_visible=0, extra_hidden=0, four_visible=0, four_hidden=0
            )
            for m in PATTERN.finditer(raw):
                pair, stop = m.group(), m.start() + 1
                all_bytes.append((stop, stop))
                j = seams.get(stop)
                side = "visible" if j is not None else "hidden"
                occurrences[src, side][pair] += 1
                if pair in EXTRA:
                    delta["extra_" + side] += 1
                    if pair in invariant:
                        delta["four_" + side] += 1
                if j is None:
                    g.require(pair not in invariant, "Internal occurrence of invariant pair")
                    continue
                c564.append((j, stop))
                if pair in invariant:
                    c504.append((j, stop))
                if pair in COMMON:
                    c500.append((j, stop))
            g.require(len(c564) == len(seams), "Unaccounted native boundary")
            g.require(c500 == g.find_cuts(ids, traits)[2], "Different G2 cut list")
            g.require(len(c504) == len(c500) + delta["four_visible"], "Extra invariant count")
            g.require(len(c564) == len(c500) + delta["extra_visible"], "Extra visible count")
            g.require(len(all_bytes) == len(c564) + delta["extra_hidden"], "Hidden count")
            for scope in (group, "all"):
                summaries[src, scope].update(delta)
            for test, stream, cuts in (
                ("native500", ids, c500),
                ("native504", ids, c504),
                ("native564", ids, c564),
                ("expanded564", expanded, all_bytes),
            ):
                metrics = g.compare(stream, raw, cuts, encode, gold)
                g.require(
                    not metrics["final_errors"], f"Vector mismatch {src}/{group}/{row}/{test}"
                )
                for scope in (group, "all"):
                    totals[src, scope, test].update(metrics)
        print(src, "to GPT-2 verified", dict(summaries[src, "all"]), flush=True)
    g.require(len(baseline) == 12, "Strata reference")
    for (src, group), ref in baseline.items():
        for key, val in totals[src, group, "native500"].items():
            g.require(int(ref[key]) == val, f"G2 reference {src}/{group}/{key}")
    rows = []
    for (src, group, test), c in totals.items():
        base = totals[src, group, "native500"]
        rows.append(
            dict(
                source=src,
                target="gpt",
                group=group,
                rule=test,
                **c,
                extra_cuts=c["cuts"] - base["cuts"],
                extra_early_bytes=c["early_bytes"] - base["early_bytes"],
                early_pct=f"{100 * c['early_bytes'] / c['source_bytes']:.6f}",
            )
        )
    groups = [dict(source=src, group=group, **c) for (src, group), c in summaries.items()]
    return rows, occurrences, groups


def cells(counts, examples, tables, invariant, observations):
    rows = []
    for pair in sorted(CELLS):
        row = dict(
            left_hex=pair[:1].hex(),
            right_hex=pair[1:].hex(),
            gpt_restart=1,
            qwen_restart=int(pair in COMMON),
            tulu_restart=int(pair in COMMON),
            gpt_invariant_across_sources=int(pair in invariant),
        )
        for name in g.NAMES:
            example = examples[name].get(pair)
            i, j = example or ("", "")
            row[name + "_internal_positions"] = counts[name][pair]
            row[name + "_example_id"] = i
            row[name + "_example_offset"] = j
            row[name + "_example_hex"] = tables[name][i].hex() if example else ""
        for src in SOURCES:
            for side in ("visible", "hidden"):
                row[src + "_" + side] = observations[src, side][pair]
        rows.append(row)
    return rows


def prefix_examples(models, tables, units):
    """A universally stable left vector can still fail the restart identity."""
    result = []
    for src, dst, y in (("tulu", "qwen", 50718), ("qwen", "tulu", 49618)):
        source, target = models[src], models[dst]
        x = 31
        g.require(tables[src][x] == b"@" and tables[src][y] == b"\r\n\t\r\n", "Source example")

        def encode(ids):
            text = source.decode(ids, skip_special_tokens=False)
            return target.encode(text, add_special_tokens=False).ids

        left, right, full = encode([x]), encode([y]), encode([x, y])
        first = target.encode("@\r\n", add_special_tokens=False).ids
        g.require(left == [31] and first == [31, 319] and full != left + right, "Prefix example")
        for z in [[]] + [[units[src][b]] for b in range(256)]:
            text = source.decode([x, y] + z, skip_special_tokens=False)
            span = target.pre_tokenizer.pre_tokenize_str(text)[0][1]
            g.require(
                span == (0, 3) and encode([x, y] + z)[: len(first)] == first,
                "Unexpected first piece",
            )
        result.append(
            dict(
                source=src,
                target=dst,
                x=x,
                y=y,
                y_hex=tables[src][y].hex(),
                first_piece_hex=b"@\r\n".hex(),
                first_piece_ids=" ".join(map(str, first)),
                left_ids=" ".join(map(str, left)),
                right_ids=" ".join(map(str, right)),
                full_ids=" ".join(map(str, full)),
                finite_checks=257,
            )
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument(
        "--package",
        type=Path,
        default=HERE.parent,
        help="Supplement root if this folder is detached",
    )
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    sys.path.insert(0, str(args.package / "extended_guard"))
    import guard as g
    import edges

    g.require(g.tokenizers.__version__ == "0.22.2", "Requires tokenizers==0.22.2")
    models = {k: g.tokenizer(args.assets, k) for k in g.NAMES}
    tables = {k: g.byte_table(m) for k, m in models.items()}
    counts, examples, units, invariant, classes = scan(models, tables, args.assets)
    save("prefix", prefix_examples(models, tables, units), args.check)
    stats, observations, groups = measure(args.assets, models, tables, units, invariant)
    save("classes", classes, args.check)
    save("cells", cells(counts, examples, tables, invariant, observations), args.check)
    save("coverage", stats, args.check)
    save("occurrences", groups, args.check)
