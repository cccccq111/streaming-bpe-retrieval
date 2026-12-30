"""Paired byte expansion for the two sources that hide unsafe restart pairs."""

from pathlib import Path
import argparse, sys, csv
import numpy as np
from arrivals import g, save, HERE

sys.path.insert(0, str(HERE.parent / "retrieval"))
import retrieve as rr


def vectors(raw, offsets, frag):
    out = []
    start = 0
    for stop in offsets:
        out.extend(frag(raw[start:stop]))
        start = stop
    out.extend(frag(raw[start:]))
    return out


def run(root, src, dst):
    source = g.tokenizer(root, src)
    tbl = g.byte_table(source)
    unit = {v[0]: i for i, v in enumerate(tbl) if len(v) == 1}
    assert len(unit) == 256
    target = g.tokenizer(root, dst)
    frag = g.cached_target(target)

    def native(t):
        return target.encode(t, add_special_tokens=False).ids

    def encode(t):
        return source.encode(t, add_special_tokens=False).ids

    def decode(ids):
        return source.decode(ids, skip_special_tokens=False)

    lib, queries = rr.stream(root)
    q = {(k, i): t for k, i, t in queries}
    index = []
    vec = []
    meta = []
    for k, i, text, _ in g.samples(root):
        ids = encode(text)
        raw = b"".join(tbl[j] for j in ids)
        data = decode(ids)
        expanded = [unit[b] for b in raw]
        assert decode(expanded) == data == raw.decode("utf8")
        seams = set()
        p = 0
        for j in ids:
            p += len(tbl[j])
            seams.add(p)
        allcuts = [
            j
            for j in range(1, len(raw))
            if 33 <= raw[j - 1] <= 126 and raw[j] in (9, 10, 11, 12, 13, 32)
        ]
        visible = [j for j in allcuts if j in seams]
        common = [j for j in allcuts if raw[j] not in (10, 13) or raw[j - 1 : j].isalnum()]
        assert set(common) <= seams
        gold = native(data)
        g2 = vectors(raw, common, frag)
        intact = vectors(raw, visible, frag)
        exposed = vectors(raw, allcuts, frag)
        assert gold == g2 == intact
        err = int(gold != exposed)
        if err:
            assert len(allcuts) > len(visible)
        meta.append(
            [
                src,
                dst,
                k,
                i,
                len(raw),
                len(ids),
                len(common),
                len(visible),
                len(allcuts),
                int(gold != g2),
                int(gold != intact),
                err,
            ]
        )
        if (k, i) in q:
            assert text == q[k, i]
            index.append([src, dst, k, i, err])
            vec.append((gold, exposed))
    assert len(meta) == 5414 and len(index) == len(q) == 1038
    n = target.get_vocab_size(with_added_tokens=True)
    gallery = rr.matrix((native(decode(encode(t))) for k, i, t in lib), n)
    idf = 1 + np.log((1 + len(lib)) / (1 + np.bincount(gallery.indices, minlength=n)))
    base = rr.norm(gallery, idf)
    ranks = []
    for values in zip(*vec):
        order, tie = rr.search(rr.norm(rr.matrix(values, n), idf), base)
        assert not tie.any()
        ranks.append(order.tolist())
    with (HERE / "all_pairs_search.csv").open() as f:
        expected = {
            (r["domain"], int(r["index"])): [int(r["rank" + str(i)]) for i in range(1, 11)]
            for r in csv.DictReader(f)
            if r["source"] == src and r["target"] == dst
        }
    for row, a, b in zip(index, *ranks):
        assert a == expected[row[2], row[3]] and (row[4] or a == b)
        row.extend([int(a[0] != b[0]), len(set(a) & set(b)), int(a != b), *b])
    print(
        src,
        dst,
        "errors",
        sum(r[-1] for r in meta),
        "query metrics",
        [sum(r[i] for r in index) for i in range(4, 8)],
        flush=True,
    )
    return meta, index


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert g.tokenizers.__version__ == "0.22.2"
    meta = []
    index = []
    for s, t in [("qwen", "tulu"), ("tulu", "qwen")]:
        z, k = run(a.assets, s, t)
        meta += z
        index += k
    save(
        "expanded.csv",
        "source target domain index bytes ids g2_cuts native_cuts expanded_cuts g2_error native_error expanded_error".split(),
        meta,
        a.check,
    )
    save(
        "expanded_search.csv",
        "source target domain index vector_error top1_changed overlap10 ordered_changed".split()
        + ["rank" + str(i) for i in range(1, 11)],
        index,
        a.check,
    )
