"""Matched evaluation of character transitions from Zhang & Cao, Appendix S4.

This is an independent predicate experiment, not the authors' tokenizer or
chunk scheduler. See README.md for the text restrictions and denominators.
"""

import argparse
import csv
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SPACE = (9, 10, 11, 12, 13, 32)
DOMAIN = SPACE + tuple(range(33, 127))


def cls(x):
    if 65 <= x <= 90 or 97 <= x <= 122:
        return "L"
    if 48 <= x <= 57:
        return "N"
    if x in SPACE:
        return "W"
    if 33 <= x <= 126:
        return "O"
    return "-"


def s4(a, b):
    # Only classify the selected 100 ASCII characters. Non-ASCII bytes do
    # not represent the paper's O class and are never accepted here.
    pair = cls(a) + cls(b)
    return (
        pair in ("LN", "LO", "LW", "NL", "NO", "NW", "ON", "OW")
        and not (pair == "OW" and b in (10, 13))
        and not (pair == "LO" and b == 39)
    )


LOOKUP = tuple(bytes(int(s4(a, b)) for b in range(256)) for a in range(256))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(name, records, check):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    path = HERE / (name + ".csv")
    if check:
        if path.read_text(encoding="utf-8-sig") != buf.getvalue():
            raise ValueError(f"Disagreement with {path}")
    else:
        path.write_bytes(buf.getvalue().encode("utf-8"))


def pair_grid(g, data, assets):
    meta = {
        (int(r["left_hex"], 16), int(r["right_hex"], 16)): r
        for r in read(data / "targets/cells.csv")
    }
    table = [bytes([a]) for a in range(256)]
    info = g.classify(table)
    models = {k: g.tokenizer(assets, k) for k in g.NAMES}
    out = []
    for a, b in product(DOMAIN, repeat=2):
        ref = meta.get((a, b))
        g2 = bool(g.find_cuts([a, b], info)[2])
        row = dict(
            left=a,
            right=b,
            transition=cls(a) + cls(b),
            in_U=int(bool(ref)),
            s4_ascii=int(s4(a, b)),
            s4_w=int(s4(a, b) and cls(b) == "W"),
            g2=int(g2),
        )
        for dst, model in models.items():
            row[dst + "_valid"] = ref[dst + "_restart"] if ref else ""
            row[dst + "_internal"] = ref[dst + "_internal_positions"] if ref else ""
            if ref:
                # One obstruction attempt per cell. A successful test alone
                # is not a certificate for arbitrary continuations.
                x = chr(a)
                y = {13: "\r\n\t\r\n", 10: "\n \n"}.get(b, chr(b))

                def enc(t):
                    return model.encode(t, add_special_tokens=False).ids

                row[dst + "_test_equal"] = int(enc(x + y) == enc(x) + enc(y))
            else:
                row[dst + "_test_equal"] = ""
        out.append(row)
    return out


def prefixes(g, assets):
    out = []
    for target in g.NAMES:
        model = g.tokenizer(assets, target)
        added = json.loads(g.asset(assets, target))["added_tokens"]
        literals = [item["content"] for item in added]

        def enc(t):
            return model.encode(t, add_special_tokens=False).ids

        for item in added:
            t = item["content"]
            assert enc(t) == [item["id"]]
            for i in range(1, len(t) - 1):
                # x is the pending input, y the arriving byte, z an unseen
                # suffix. The prefix xy must contain no complete added string.
                x, y, z = t[:i], t[i], t[i + 1 :]
                if not s4(ord(x[-1]), ord(y)) or any(w in x + y for w in literals):
                    continue
                join = lambda ids: " ".join(map(str, ids))
                out.append(
                    dict(
                        target=target,
                        added_id=item["id"],
                        special=int(item["special"]),
                        cut=i,
                        literal_hex=t.encode().hex(),
                        transition=cls(ord(x[-1])) + cls(ord(y)),
                        prefix=join(enc(x + y)),
                        split_prefix=join(enc(x) + enc(y)),
                        complete=join(enc(t)),
                        split_complete=join(enc(x) + enc(y + z)),
                    )
                )
    return out


def metrics(ids, cuts):
    # Each pair is (number of IDs to the left, raw byte offset).
    j = last = single = 0
    for k, end in cuts:
        if k == j + 1:
            single += end - last
        j, last = k, end
    return len(cuts), last, single


def reencode(raw, positions, fragment):
    output = []
    start = 0
    for stop in positions:
        output.extend(fragment(raw[start:stop]))
        start = stop
    output.extend(fragment(raw[start:]))
    return output


def source_run(options):
    src, assets, data = options
    sys.path.insert(0, str(data / "extended_guard"))
    import guard as g

    assert g.tokenizers.__version__ == "0.22.2"
    source = g.tokenizer(assets, src)
    spell = g.byte_table(source)
    traits = g.classify(spell)
    byte = {s[0]: i for i, s in enumerate(spell) if len(s) == 1}
    assert len(byte) == 256
    literals = sorted(
        {
            r["content"]
            for name in g.NAMES
            for r in json.loads(g.asset(assets, name))["added_tokens"]
        }
    )
    targets = {name: g.tokenizer(assets, name) for name in g.NAMES if name != src}
    enc = {k: g.cached_target(t) for k, t in targets.items()}
    rows = []
    for group, i, text, _ in g.samples(assets):
        ids = source.encode(text, add_special_tokens=False).ids
        native = source.decode(ids, skip_special_tokens=False)
        raw = b"".join(map(spell.__getitem__, ids))
        assert (
            raw == native.encode()
            and source.decode([byte[v] for v in raw], skip_special_tokens=False) == native
        )
        # Independent character predicate on the byte stream. For W every
        # accepted position uses two ASCII bytes, even in mixed UTF-8.
        wide = [j for j, (a, b) in enumerate(zip(raw, raw[1:]), 1) if LOOKUP[a][b]]
        narrow = [j for j in wide if raw[j] in SPACE]
        seam = {}
        end = 0
        for j, token in enumerate(ids, 1):
            end += len(spell[token])
            seam[end] = j
        w = [(seam[j], j) for j in narrow if j in seam]
        direct = g.find_cuts(ids, traits)[2]
        assert w == direct and len(w) == len(narrow)
        wc, we, ws = metrics(ids, w)
        # The wider comparison has the same documents, in the same order,
        # for every direction. Do not choose the subset on the outcome.
        eligible = text.isascii() and all(ord(c) in DOMAIN for c in text)
        eligible = eligible and not any(lit in text for lit in literals)
        if eligible:
            assert text == native
            for tok in targets.values():
                if tok.normalizer:
                    assert tok.normalizer.normalize_str(native) == native
            visible = [(seam[j], j) for j in wide if j in seam]
            ac, ae, ass = metrics(ids, visible)
            hidden = len(wide) - ac
        for dst, tok in targets.items():
            gold = tok.encode(native, add_special_tokens=False).ids
            # The segmentations for G2 and S4-W were checked offset by
            # offset. Encode their common partition once, including the tail.
            short = reencode(raw, narrow, enc[dst])
            v = dict(
                source=src,
                target=dst,
                group=group,
                index=i,
                bytes=len(raw),
                ids=len(ids),
                g2_cuts=len(direct),
                s4w_raw=len(narrow),
                s4w_visible=wc,
                s4w_early=we,
                s4w_single=ws,
                s4w_error=int(short != gold),
                eligible=int(eligible),
            )
            if eligible:
                wide_vec = reencode(raw, wide, enc[dst])
                seam_vec = (
                    wide_vec if hidden == 0 else reencode(raw, [p for _, p in visible], enc[dst])
                )
                values = (
                    len(wide),
                    ac,
                    ae,
                    ass,
                    hidden,
                    int(wide_vec != gold),
                    int(seam_vec != gold),
                )
            else:
                values = ("",) * 7
            v.update(
                zip(
                    (
                        "s4a_raw",
                        "s4a_visible",
                        "s4a_early",
                        "s4a_single",
                        "s4a_hidden",
                        "s4a_raw_error",
                        "s4a_visible_error",
                    ),
                    values,
                )
            )
            rows.append(v)
        if len(rows) % 3000 == 0:
            print(src, len(rows) // 2, "documents", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=HERE.parent)
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    assets, data = args.assets.resolve(), args.data.resolve()
    sys.path.insert(0, str(data / "extended_guard"))
    import guard as g

    assert g.tokenizers.__version__ == "0.22.2"
    save("pairs", pair_grid(g, data, assets), args.check)
    save("prefixes", prefixes(g, assets), args.check)
    jobs = [(s, assets, data) for s in g.NAMES]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for part in pool.map(source_run, jobs) for r in part]
    save("documents", rows, args.check)
    from check import verify

    verify(data, args.check)
    print("Verified" if args.check else "Wrote", len(rows), "directed document records.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
