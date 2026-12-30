"""Canonical-gallery nearest neighbours, with three ways to convert the queries."""

from pathlib import Path
import argparse, sys, csv, hashlib, collections, io, json, os, platform
from functools import lru_cache
import numpy as np
import scipy
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "extended_guard"))
sys.dont_write_bytecode = True
import guard as g

G = ("wiki", "gsm8k", "finqa", "code", "multi")


def stream(root):
    groups = {q: [] for q in G}
    for corpus in g.CORPORA:
        for ix, d in enumerate(json.loads(g.asset(root, corpus))):
            group = d["domain"] if corpus == "panel" else corpus
            if group in G:
                raw = d["text"] if corpus == "panel" else d
                groups[group].append(
                    (hashlib.sha256(f"PAA-retrieval-v1/{group}/{ix}".encode()).digest(), ix, raw)
                )
    q = []
    lib = []
    for group, x in groups.items():
        for i, (_, ix, raw) in enumerate(sorted(x)):
            (q if i % 5 == 0 else lib).append((group, ix, raw))
    assert len(set(t[2] for t in lib + q)) == 5184
    return lib, q


def matrix(vectors, n):
    ptr = [0]
    ind = []
    wt = []
    for row in vectors:
        counts = collections.Counter(row)
        for i, c in sorted(counts.items()):
            ind.append(i)
            wt.append(c)
        ptr.append(len(ind))
    return csr_matrix((np.asarray(wt, float), ind, ptr), shape=(len(ptr) - 1, n))


def norm(a, idf):
    a.data *= idf[a.indices]
    mag = np.sqrt(np.asarray(a.multiply(a).sum(axis=1)).ravel())
    assert np.all(mag > 0)
    a.data /= np.repeat(mag, np.diff(a.indptr))
    return a


def search(query, base):
    scores = (query @ base.T).toarray()
    order = np.argsort(-scores, axis=1, kind="stable")[:, :10]
    tied = (scores == scores.max(axis=1, keepdims=True)).sum(axis=1) > 1
    return order, tied


def run(root, check):
    lib, q = stream(root)
    write(
        "gallery.csv",
        ["position", "group", "index"],
        [(i, a, b) for i, (a, b, _) in enumerate(lib)],
        check,
    )
    subset = [("question", b, t.split(chr(10), 1)[0]) for a, b, t in q if a == "gsm8k"]
    assert len(subset) == 205 and all(x[2].strip() for x in subset)
    q += subset
    results = []
    ranks = []
    assert g.tokenizers.__version__ == "0.22.2"
    for name in g.NAMES:
        src = g.tokenizer(root, name)
        tbl = g.byte_table(src)
        traits = g.classify(tbl)

        def to_ids(x):
            return src.encode(x, add_special_tokens=False).ids

        def full(x):
            return src.decode(to_ids(x), skip_special_tokens=False)

        gallery = [full(x[2]) for x in lib]
        items = [(a, b, to_ids(x)) for a, b, x in q]
        rawquery = [src.decode(v, skip_special_tokens=False) for a, b, v in items]
        assert not set(gallery).intersection(rawquery)
        print(
            name,
            len(gallery),
            len(items),
            "unique texts",
            len(set(gallery)),
            len(set(rawquery)),
            flush=True,
        )
        for dst in g.NAMES:
            if dst == name:
                continue
            tok = g.tokenizer(root, dst)
            n = tok.get_vocab_size(with_added_tokens=True)

            def native(z):
                return tok.encode(z, add_special_tokens=False).ids

            @lru_cache(maxsize=65536)
            def enc(z):
                return tuple(native(z.decode("utf8", "replace")))

            base = matrix(map(native, gallery), n)
            idf = 1 + np.log((1 + len(lib)) / (1 + np.bincount(base.indices, minlength=n)))
            base = norm(base, idf)
            gold = [native(s) for s in rawquery]
            goldmap = norm(matrix(gold, n), idf)
            neighbors, tie = search(goldmap, base)
            for arm in ("per_id", "aligned", "G2"):

                def convert(v):
                    parts = [tbl[t] for t in v]
                    a = 0
                    ids = []
                    if arm == "G2":
                        raw = b"".join(parts)
                        for _, e in g.find_cuts(v, traits)[2]:
                            ids.extend(enc(raw[a:e]))
                            a = e
                        ids.extend(enc(raw[a:]))
                        return ids
                    for k, y in enumerate(parts):
                        if arm == "aligned" and k + 1 < len(v) and 128 <= parts[k + 1][0] <= 191:
                            continue
                        ids.extend(enc(y if k == a else b"".join(parts[a : k + 1])))
                        a = k + 1
                    return ids

                converted = [convert(x[2]) for x in items]
                vectors = norm(matrix(converted, n), idf)
                order, atie = search(vectors, base)
                diff = np.asarray((goldmap != vectors).sum(axis=1)).ravel() > 0
                for i, (domain, index, _) in enumerate(items):
                    delta = int(converted[i] != gold[i])
                    switch = int(order[i, 0] != neighbors[i, 0])
                    overlap = len(set(order[i]).intersection(neighbors[i]))
                    if arm == "G2":
                        assert (delta, switch, overlap, int(diff[i])) == (0, 0, 10, 0)
                    ranks.append([name, dst, domain, index, arm, *neighbors[i], *order[i]])
                    if arm == "G2":
                        assert (order[i] == neighbors[i]).all()
                    results.append(
                        [
                            name,
                            dst,
                            domain,
                            index,
                            arm,
                            delta,
                            int(diff[i]),
                            switch,
                            overlap,
                            int(tie[i]),
                            int(atie[i]),
                        ]
                    )
                print(name, dst, arm, "changed", sum(order[:, 0] != neighbors[:, 0]), flush=True)
    write(
        "top10.csv",
        H[:5] + [x + str(i + 1) for x in ("ref", "rank") for i in range(10)],
        ranks,
        check,
    )
    questions = [x for x in results if x[2] == "question"]
    write("question_only.csv", H, questions, check)
    for arm in ("per_id", "aligned", "G2"):
        vals = [x for x in questions if x[4] == arm]
        print(
            "Question only:",
            arm,
            len(vals),
            sum(x[7] for x in vals),
            sum(x[8] for x in vals),
            sum(x[9] + x[10] for x in vals),
        )
    return [x for x in results if x[2] != "question"]


H = "source target domain index arm vector_error feature_error top1_changed overlap10 ref_tie query_tie".split()


def write(name, head, rows, check):
    b = io.StringIO()
    w = csv.writer(b, lineterminator="\n")
    w.writerow(head)
    w.writerows(rows)
    path = HERE / name
    if check:
        assert b.getvalue() == path.read_text("utf-8")
    else:
        path.write_bytes(b.getvalue().encode())


def summarize(x, check):
    total = []
    for key in ["all", "domain", "direction"]:
        for label in (
            ["all"]
            if key == "all"
            else G
            if key == "domain"
            else [s + "-" + t for s in g.NAMES for t in g.NAMES if s != t]
        ):
            for arm in ["per_id", "aligned", "G2"]:
                r = [
                    a
                    for a in x
                    if a[4] == arm
                    and (
                        key == "all"
                        or (key == "domain" and a[2] == label)
                        or (key == "direction" and "-".join(a[:2]) == label)
                    )
                ]
                m = len(r)
                n = sum(a[7] for a in r)
                over = sum(a[8] for a in r)
                unique = [a for a in r if not (a[9] or a[10])]
                total.append(
                    [
                        key,
                        label,
                        arm,
                        m,
                        sum(a[5] for a in r),
                        sum(a[6] for a in r),
                        n,
                        round(100 * n / m, 6),
                        over,
                        round(10 * over / m, 6),
                        len(unique),
                        sum(a[7] for a in unique),
                    ]
                )
    write(
        "summary.csv",
        "by group arm cases vector_errors feature_errors top1_changes top1_pct shared_neighbors overlap_pct untied_cases untied_changes".split(),
        total,
        check,
    )
    print(total[:3])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    r = run(a.assets, a.check)
    write("queries.csv", H, r, a.check)
    summarize(r, a.check)
    if not a.check:
        (HERE / "versions.json").write_text(
            json.dumps(
                dict(
                    Python=platform.python_version(),
                    scipy=scipy.__version__,
                    numpy=np.__version__,
                    tokenizers=g.tokenizers.__version__,
                ),
                indent=2,
            )
            + "\n"
        )
