"""Nearest-neighbour ablation with every visible graphic/whitespace pair accepted."""

from pathlib import Path
import argparse, sys, csv
import numpy as np
from arrivals import g, save, HERE

sys.path.insert(0, str(HERE.parent / "retrieval"))
import retrieve as rr

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    root = args.assets
    assert g.tokenizers.__version__ == "0.22.2"
    lib, queries = rr.stream(root)
    with (rr.HERE / "top10.csv").open() as f:
        expected = {
            (x["source"], x["target"], x["domain"], int(x["index"])): [
                int(x["ref" + str(i)]) for i in range(1, 11)
            ]
            for x in csv.DictReader(f)
            if x["arm"] == "G2" and x["domain"] != "question"
        }
    assert len(expected) == 6228
    rows = []
    for source in g.NAMES:
        src = g.tokenizer(root, source)
        tbl = g.byte_table(src)

        def encode(t):
            return src.encode(t, add_special_tokens=False).ids

        def decode(ids):
            return src.decode(ids, skip_special_tokens=False)

        gallery = [decode(encode(x[2])) for x in lib]
        items = [(k, i, encode(t)) for k, i, t in queries]
        for dst in g.NAMES:
            if dst == source:
                continue
            tok = g.tokenizer(root, dst)
            frag = g.cached_target(tok)

            def native(t):
                return tok.encode(t, add_special_tokens=False).ids

            def translate(ids):
                buf = bytearray()
                out = []
                for i in ids:
                    piece = tbl[i]
                    if buf and 33 <= buf[-1] <= 126 and piece[0] in g.H + g.J:
                        out.extend(frag(bytes(buf)))
                        buf.clear()
                    buf.extend(piece)
                out.extend(frag(bytes(buf)))
                return out

            n = tok.get_vocab_size(with_added_tokens=True)
            base = rr.matrix(map(native, gallery), n)
            idf = 1 + np.log((1 + len(lib)) / (1 + np.bincount(base.indices, minlength=n)))
            base = rr.norm(base, idf)
            gold = [native(decode(ids)) for k, i, ids in items]
            pred = [translate(ids) for k, i, ids in items]
            ranks = []
            for values in (gold, pred):
                order, tie = rr.search(rr.norm(rr.matrix(values, n), idf), base)
                assert not tie.any()
                ranks.append(order.tolist())
            num = 0
            for j, (k, i, ids) in enumerate(items):
                a, b = ranks[0][j], ranks[1][j]
                assert a == expected[source, dst, k, i]
                e = int(gold[j] != pred[j])
                if not e:
                    assert a == b
                changed = int(a[0] != b[0])
                num += changed
                rows.append([source, dst, k, i, e, changed, len(set(a) & set(b)), int(a != b), *b])
            print(source, dst, num, flush=True)
    save(
        "all_pairs_search.csv",
        "source target domain index vector_error top1_changed overlap10 ordered_changed".split()
        + ["rank" + str(i) for i in range(1, 11)],
        rows,
        args.check,
    )
    print(
        "cases errors top1 overlap ordered_changes",
        len(rows),
        [sum(t[i] for t in rows) for i in range(4, 8)],
    )
