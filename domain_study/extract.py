"""Collect paired document counts, with no target duplication or text export."""

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBE = HERE.parent / "probe"
sys.dont_write_bytecode = True
sys.path.insert(0, str(PROBE))
from probe import CORPORA, NAMES, asset, byte_table, require, tokenizer, tokenizers

PATTERN = re.compile(rb"(?=[A-Za-z0-9] [A-Za-z])")


def measurements(model, table, left, right, text):
    ids = model.encode(text, add_special_tokens=False).ids
    pieces = [table[i] for i in ids]
    decoded = b"".join(pieces)
    require(
        ids and decoded == model.decode(ids, skip_special_tokens=False).encode(),
        "Decoder disagreement",
    )
    opportunities = sum(1 for _ in PATTERN.finditer(decoded))
    last = cuts = early_singletons = early_singleton_bytes = 0
    for j in range(1, len(ids)):
        if left[ids[j - 1]] and right[ids[j]]:
            cuts += 1
            if j - last == 1:
                early_singletons += 1
                early_singleton_bytes += len(pieces[last])
            last = j
    released = sum(map(len, pieces[:last]))
    require(
        0 <= early_singleton_bytes <= released < len(decoded) and cuts <= opportunities,
        "Bad counts",
    )
    return dict(
        source_ids=len(ids),
        source_bytes=len(decoded),
        opportunities=opportunities,
        cuts=cuts,
        early_bytes=released,
        early_singletons=early_singletons,
        early_singleton_bytes=early_singleton_bytes,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    require(tokenizers.__version__ == "0.22.2", "Requires tokenizers 0.22.2")
    gold = json.loads((PROBE / "probe.json").read_bytes())["records"]
    corpora = {k: json.loads(asset(args.assets, k)) for k in CORPORA}
    rows = {}
    seen = {}
    for corpus, data in corpora.items():
        for index, x in enumerate(data):
            text = x["text"] if corpus == "panel" else x
            raw = text.encode()
            domain = x["domain"] if corpus == "panel" else corpus
            rows[corpus, index] = dict(
                corpus=corpus,
                index=index,
                domain=domain,
                original_bytes=len(raw),
                nonascii_bytes=sum(i > 127 for i in raw),
                repeat_of=seen.setdefault(raw, len(rows)),
            )
    for name in NAMES:
        model = tokenizer(args.assets, name)
        table = byte_table(model)
        left = [b[-1:].isalnum() for b in table]
        right = [b[:1] == b" " and b[1:2].isalpha() for b in table]
        for corpus, data in corpora.items():
            counted = []
            for index, x in enumerate(data):
                m = measurements(model, table, left, right, x["text"] if corpus == "panel" else x)
                counted.append(m)
                rows[corpus, index].update({name + "_" + k: v for k, v in m.items()})
            controls = [r for r in gold if r["source"] == name and r["workload"] == corpus]
            require(len(controls) == 2, "Missing controls")
            for r in controls:
                require(sum(m["cuts"] > 0 for m in counted) == r["cases_with_cut"], "Activity")
                for k in [
                    "source_ids",
                    "source_bytes",
                    "cuts",
                    "early_singletons",
                    "early_singleton_bytes",
                ]:
                    require(sum(m[k] for m in counted) == r[k], name + " " + corpus + " " + k)
            print(name, corpus, len(counted), "matched both paired controls", flush=True)
    require(len(rows) == 5414, "Document count")
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(next(iter(rows.values()))), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows.values())
    path = HERE / "documents.csv"
    if args.check:
        require(path.read_text(encoding="utf-8") == out.getvalue(), "Document measurements differ")
    else:
        path.write_bytes(out.getvalue().encode("utf-8"))
    print(len(rows), "documents,", len(seen), "distinct byte strings")


if __name__ == "__main__":
    main()
