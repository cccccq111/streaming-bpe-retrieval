"""Recompute FinQA rankings under exclusions. Use --check to preserve the archive."""

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOMAINS = ("wiki", "gsm8k", "finqa", "code", "multi")
ARMS = ("per_id", "aligned", "G2")
SETTINGS = ("original", "mask_page", "holdout_report", "holdout_issuer")
NAMES = ("gpt", "qwen", "tulu")
RANKS = ("ref", "per_id", "aligned", "G2")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        yield from csv.DictReader(fp)


def save(file, header, rows, check):
    data = io.StringIO()
    writer = csv.writer(data, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    dest = HERE / file
    if check:
        if dest.read_text("utf-8") != data.getvalue():
            raise ValueError(f"Different results for {dest}")
    else:
        dest.write_bytes(data.getvalue().encode("utf-8"))


def registry(root):
    pages = {
        int(t["benchmark_row"]): tuple(t["finqa_page"].split("/"))
        for t in read(root / "corpus/finqa_mapping.csv")
    }
    assert set(pages) == set(range(1024)) and all(len(p) == 3 for p in pages.values())
    gal = [(t["group"], int(t["index"])) for t in read(root / "retrieval/gallery.csv")]
    # Recreate all five strata, including the global indices within the mixed panel.
    records = {k: list(range(n)) for k, n in zip(DOMAINS, (2048, 1024, 1024))}
    records.update(code=[], multi=[])
    for row in read(root / "panel/manifest.csv"):
        if row["group"] in ("code", "multi"):
            records[row["group"]].append(int(row["index"]))
    queries, expected = [], []
    for name, group in records.items():

        def sort_key(i):
            return hashlib.sha256(f"PAA-retrieval-v1/{name}/{i}".encode()).digest()

        for pos, i in enumerate(sorted(group, key=sort_key)):
            (queries if pos % 5 == 0 else expected).append((name, i))
    assert gal == expected and len(gal) == 4146 and len(queries) == 1038
    query = [i for name, i in queries if name == "finqa"]
    assert len(query) == len(set(query)) == 205
    page_at = {p: pages[i] for p, (name, i) in enumerate(gal) if name == "finqa"}
    allowed = {}
    for setting, level in zip(SETTINGS, (0, 3, 2, 1)):
        groups = {pages[i][:level] for i in query}
        blocked = {p for p, code in page_at.items() if code[:level] in groups}
        if level == 0:
            blocked = set()
        for i in query:
            if level == 3:
                blocked = {p for p, code in page_at.items() if code == pages[i]}
            allowed[setting, i] = frozenset(blocked)
    return pages, gal, query, page_at, allowed


def run(root, assets, check):
    import numpy as np
    from scipy.sparse import csr_matrix

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root / "extended_guard"))
    import guard

    assert guard.tokenizers.__version__ == "0.22.2"
    pages, gal, query, page_at, blocked = registry(root)
    texts = {}
    for name in guard.CORPORA:
        for i, row in enumerate(json.loads(guard.asset(assets, name))):
            domain = row["domain"] if name == "panel" else name
            if domain in DOMAINS:
                texts[domain, i] = row["text"] if name == "panel" else row
    assert len(texts) == len(set(texts.values())) == 5184
    for entry in read(root / "corpus/finqa_mapping.csv"):
        raw = texts["finqa", int(entry["benchmark_row"])].encode()
        assert hashlib.sha256(raw).hexdigest() == entry["text_sha256"]

    # The report payload before the final line uniquely identifies the page in this slice.
    contexts = {i: texts["finqa", i].rsplit("\n", 1)[0] for i in pages}
    assert len(set(contexts.values())) == len(set(pages.values())) == 378
    assert len({(contexts[i], pages[i]) for i in pages}) == 378

    def counts(rows):
        indices, values, ptr = [], [], [0]
        for row in rows:
            for key, count in sorted(Counter(row).items()):
                indices.append(key)
                values.append(count)
            ptr.append(len(indices))
        return csr_matrix(
            (np.asarray(values, dtype=float), indices, ptr), shape=(len(ptr) - 1, vocab)
        )

    def weighted(x, idf):
        result = x.copy()
        result.data *= idf[result.indices]
        norms = np.sqrt(result.multiply(result).sum(axis=1).A1)
        assert np.min(norms) > 0
        result.data /= np.repeat(norms, np.diff(result.indptr))
        return result

    results = []
    for src in NAMES:
        origin = guard.tokenizer(assets, src)
        table = guard.byte_table(origin)
        traits = guard.classify(table)

        def encode(x):
            return origin.encode(x, add_special_tokens=False).ids

        def decode(ids):
            return origin.decode(ids, skip_special_tokens=False)

        gallery = [decode(encode(texts[key])) for key in gal]
        query_ids = [encode(texts["finqa", i]) for i in query]
        decoded = [decode(ids) for ids in query_ids]
        assert not set(decoded).intersection(gallery)
        assert all(
            b"".join(table[k] for k in ids) == text.encode()
            for ids, text in zip(query_ids, decoded)
        )
        for dst in NAMES:
            if src == dst:
                continue
            target = guard.tokenizer(assets, dst)
            vocab = target.get_vocab_size(with_added_tokens=True)

            def native(s):
                return target.encode(s, add_special_tokens=False).ids

            @lru_cache(maxsize=65536)
            def fragment(b):
                return tuple(native(b.decode("utf-8", errors="replace")))

            def parts(ids, arm):
                chunks = [table[k] for k in ids]
                if arm == "G2":
                    data = b"".join(chunks)
                    start = 0
                    for _, stop in guard.find_cuts(ids, traits)[2]:
                        yield from fragment(data[start:stop])
                        start = stop
                    yield from fragment(data[start:])
                else:
                    start = 0
                    for j in range(1, len(chunks) + 1):
                        if arm == "aligned" and j < len(chunks) and chunks[j][0] & 192 == 128:
                            continue
                        yield from fragment(b"".join(chunks[start:j]))
                        start = j

            base = counts(map(native, gallery))
            vectors = {"ref": [native(s) for s in decoded]}
            for arm in ARMS:
                vectors[arm] = [list(parts(ids, arm)) for ids in query_ids]
            assert vectors["G2"] == vectors["ref"]
            # Equal controls are checked here, not assumed from their aggregate percentages.
            assert vectors["per_id"] == vectors["aligned"]
            print(src, dst, "identical controls", len(query), flush=True)
            features = {a: counts(rows) for a, rows in vectors.items()}
            for setting in SETTINGS:
                keep = np.array(
                    [
                        i
                        for i in range(len(gal))
                        if setting == "mask_page" or i not in blocked[setting, query[0]]
                    ]
                )
                index = base[keep]
                freq = np.bincount(index.indices, minlength=vocab)
                idf = 1.0 + np.log((len(keep) + 1) / (freq + 1))
                library = weighted(index, idf).T
                ranks, ties = {}, {}
                for arm in RANKS:
                    scores = (weighted(features[arm], idf) @ library).toarray()
                    if setting == "mask_page":
                        for j, i in enumerate(query):
                            scores[j, list(blocked[setting, i])] = -np.inf
                    ties[arm] = (scores == scores.max(axis=1, keepdims=True)).sum(axis=1) > 1
                    ranks[arm] = keep[np.argsort(-scores, axis=1, kind="stable")[:, :10]]
                assert np.array_equal(ranks["G2"], ranks["ref"])
                for j, i in enumerate(query):
                    results.append(
                        [
                            setting,
                            src,
                            dst,
                            i,
                            *[int(ties[a][j]) for a in RANKS],
                            *[k for a in RANKS for k in ranks[a][j]],
                        ]
                    )
                print(
                    setting,
                    "aligned switches",
                    np.sum(ranks["aligned"][:, 0] != ranks["ref"][:, 0]),
                    flush=True,
                )

    head = ["setting", "source", "target", "index"] + [a + "_tie" for a in RANKS]
    head += [f"{a}{j}" for a in RANKS for j in range(1, 11)]
    save("ranks.csv", head, results, check)


if __name__ == "__main__":
    assert __debug__, "Enable assertions"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent, help="Root of Online Resource 2")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.data.resolve(), args.assets.resolve(), args.check)
