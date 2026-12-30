"""Recompute source-only G2 counts from byte spellings independently of guard.py."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "probe"))
from probe import NAMES, CORPORA, tokenizer, asset, byte_table, require, tokenizers
from summarize import write


def worker(arg):
    source, root = arg
    tok = tokenizer(root, source)
    table = byte_table(tok)
    out = []
    for family in CORPORA:
        for index, x in enumerate(json.loads(asset(root, family))):
            text = x["text"] if family == "panel" else x
            ids = tok.encode(text, add_special_tokens=False).ids
            parts = [table[i] for i in ids]
            end = cuts = last = early = singles = singleton_bytes = 0
            for j, part in enumerate(parts):
                if j:
                    left = parts[j - 1][-1:]
                    right = part[:1]
                    if (left.isalnum() and right in b"\r\n") or (
                        b"!" <= left <= b"~" and right in b" \t\v\f"
                    ):
                        cuts += 1
                        early = end
                        if last == j - 1:
                            singles += 1
                            singleton_bytes += len(parts[j - 1])
                        last = j
                end += len(part)
            out.append(
                dict(
                    corpus=family,
                    index=index,
                    source_ids=len(ids),
                    source_bytes=end,
                    cuts=cuts,
                    early_bytes=early,
                    early_singletons=singles,
                    early_singleton_bytes=singleton_bytes,
                )
            )
        print(source, family, flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    require(tokenizers.__version__ == "0.22.2", "Tokenizer version")
    with ProcessPoolExecutor(max_workers=3) as pool:
        cols = list(pool.map(worker, [(s, args.assets) for s in NAMES]))
    with (HERE / "documents.csv").open(encoding="utf-8") as f:
        rows = []
        for ref, *items in zip(csv.DictReader(f), *cols, strict=True):
            row = {k: ref[k] for k in ["corpus", "index", "domain"]}
            for src, part in zip(NAMES, items):
                require(
                    str(part.pop("index")) == ref["index"] and part.pop("corpus") == ref["corpus"],
                    "IDs",
                )
                for k, val in part.items():
                    key = src + "_" + k
                    require(
                        val == int(ref[key])
                        if k in ("source_ids", "source_bytes")
                        else val >= int(ref[key]),
                        key,
                    )
                    row[key] = val
            rows.append(row)
    write("g2_documents.csv", rows, args.check)
