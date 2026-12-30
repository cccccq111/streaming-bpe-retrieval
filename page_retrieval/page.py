"""Retrieve a FinQA report page using only its question. No network access."""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from check import HERE, ARMS, SOURCES, read, save, validate


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(root, assets, upstream, check):
    import guard as g

    raw = json.loads(g.asset(assets, "finqa"))
    mapping = read(root / "corpus/finqa_mapping.csv")
    assert len(mapping) == len(raw) == 1024
    original = None
    if upstream:
        data = upstream.read_bytes()
        assert sha(data) == "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc"
        original = json.loads(data)
        assert len(original) == 1147
    pages, questions = {}, []
    for i, (item, r) in enumerate(zip(raw, mapping)):
        record = item.encode("utf-8")
        assert int(r["benchmark_row"]) == i and sha(record) == r["text_sha256"]
        assert record.isascii()
        # The final LF is the separator between page bytes and the question.
        # Keep all other bytes, including any earlier line breaks and tabs.
        page, sep, query = record.rpartition(b"\n")
        assert sep and page and query and b"\r" not in query
        key = r["finqa_page"]
        assert pages.setdefault(key, page) == page
        questions.append((key, query))
        if original:
            for j in map(int, r["all_matching_rows"].split()):
                row = original[j]
                assert key == row["filename"] and query == row["qa"]["question"].encode()
                parts = row["pre_text"] + ["\t".join(t) for t in row["table"]] + row["post_text"]
                assert page == "\n".join(parts).encode()
    assert len(pages) == len(set(pages.values())) == 378
    assert len(set(q for _, q in questions)) == 1024
    assert not any(q in p for _, q in questions for p in pages.values())
    order = sorted(pages)
    position = {k: i for i, k in enumerate(order)}
    save(
        "gallery",
        [
            dict(position=j, finqa_page=k, page_bytes=len(pages[k]), page_sha256=sha(pages[k]))
            for j, k in enumerate(order)
        ],
        check,
    )
    save(
        "queries",
        [
            dict(
                benchmark_row=i,
                page_position=position[k],
                lf_offset=len(pages[k]),
                question_bytes=len(q),
                question_sha256=sha(q),
                record_sha256=mapping[i]["text_sha256"],
            )
            for i, (k, q) in enumerate(questions)
        ],
        check,
    )
    print(
        "Verified 1,024 distinct questions and 378 distinct page texts."
        + (" Upstream fields matched." if original else "")
    )
    return [pages[k].decode() for k in order], [q.decode() for _, q in questions]


def run(root, assets, upstream, check):
    sys.path.insert(0, str(root / "extended_guard"))
    sys.path.insert(0, str(root / "retrieval"))
    import guard as g
    import retrieve as rr
    import numpy as np

    assert g.tokenizers.__version__ == "0.22.2"
    pages, questions = prepare(root, assets, upstream, check)
    tokens = {s: g.tokenizer(assets, s) for s in SOURCES}
    records = []
    for src, source in tokens.items():
        table = g.byte_table(source)
        traits = g.classify(table)

        def source_stream(text):
            ids = source.encode(text, add_special_tokens=False).ids
            decoded = source.decode(ids, skip_special_tokens=False)
            assert decoded == text and decoded.encode() == b"".join(table[j] for j in ids)
            return ids, decoded

        gallery = [source_stream(p)[1] for p in pages]
        streams = [source_stream(q) for q in questions]
        assert len(set(gallery)) == 378
        assert len({q for _, q in streams}) == 1024
        assert not any(q in p for _, q in streams for p in gallery)
        assert not any("\n" in q or "\r" in q for _, q in streams)
        for dst, target in tokens.items():
            if src == dst:
                continue
            n = target.get_vocab_size(with_added_tokens=True)

            def full(text):
                return target.encode(text, add_special_tokens=False).ids

            @lru_cache(maxsize=32768)
            def encode(ids):
                return full(source.decode(list(ids), skip_special_tokens=False))

            def convert(ids, arm):
                if arm == "ref":
                    return encode(tuple(ids)), 0
                if arm == "per_id":
                    cuts = list(range(1, len(ids)))
                elif arm == "aligned":
                    cuts = [j for j in range(1, len(ids)) if not 128 <= table[ids[j]][0] < 192]
                elif arm == "All564":
                    cuts = [
                        j
                        for j in range(1, len(ids))
                        if 33 <= table[ids[j - 1]][-1] <= 126 and table[ids[j]][0] in b" \t\n\v\f\r"
                    ]
                elif arm == "G2":
                    cuts = [j for j, offset in g.find_cuts(ids, traits)[2]]
                else:
                    raise ValueError(arm)
                result, start = [], 0
                for stop in cuts + [len(ids)]:
                    result.extend(encode(tuple(ids[start:stop])))
                    start = stop
                return result, len(cuts)

            # Match the original gallery weighting. One document-frequency
            # increment per nonzero coordinate in a page, irrespective of count.
            doc = rr.matrix(map(full, gallery), n)
            df = np.bincount(doc.indices, minlength=n)
            idf = 1 + np.log((1 + len(pages)) / (1 + df))
            base = rr.norm(doc, idf)
            gold = [full(q) for _, q in streams]
            reference = rr.norm(rr.matrix(gold, n), idf)
            for arm in ARMS:
                vectors, cuts = zip(*(convert(ids, arm) for ids, _ in streams))
                mapped = rr.norm(rr.matrix(vectors, n), idf)
                diff = np.asarray((mapped != reference).sum(axis=1)).ravel() > 0
                scores = (mapped @ base.T).toarray()
                positions = np.argsort(-scores, axis=1, kind="stable")[:, :11]
                for i, pos in enumerate(positions):
                    ids = vectors[i]
                    ordered = scores[i, pos]
                    row = dict(
                        source=src,
                        target=dst,
                        arm=arm,
                        benchmark_row=i,
                        source_ids=len(streams[i][0]),
                        cuts=cuts[i],
                        target_ids=len(ids),
                        vector_sha256=sha(np.asarray(ids, dtype="<u4").tobytes()),
                        vector_error=int(ids != gold[i]),
                        feature_error=int(diff[i]),
                        top1_tie=int(ordered[0] == ordered[1]),
                        top10_tie=int(ordered[9] == ordered[10]),
                    )
                    row.update({f"rank{k + 1}": int(j) for k, j in enumerate(pos[:10])})
                    records.append(row)
                print(
                    src,
                    dst,
                    arm,
                    "vector changes",
                    sum(v != a for v, a in zip(vectors, gold)),
                    flush=True,
                )
    save("ranks", records, check)
    validate(root, check)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=HERE.parent, help="Supplement root")
    parser.add_argument("--upstream", type=Path, help="Optional official FinQA test JSON")
    parser.add_argument(
        "--check", action="store_true", help="Compare with every saved CSV, without writing"
    )
    args = parser.parse_args()
    run(args.data.resolve(), args.assets, args.upstream, args.check)
