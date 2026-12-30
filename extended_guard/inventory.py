"""Scan every supplied source spelling for internal G1 or G2 byte pairs."""

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
from guard import NAMES, H, J, asset, byte_table, require, save, tokenizer, tokenizers


def scan(assets, family):
    cfg = json.loads(asset(assets, family))
    model = set(cfg["model"]["vocab"].values())
    added = {x["id"] for x in cfg["added_tokens"]}
    source = tokenizer(assets, family)
    table = byte_table(source)
    require(model | added == set(range(len(table))), "ID inventory")
    rows = []
    for part, ids in (("all", model | added), ("model", model), ("added", added)):
        hits = {g: [] for g in ("G1", "G2")}
        count = {g: 0 for g in hits}
        for i in sorted(ids):
            s = table[i]
            for j in range(1, len(s)):
                a, b = s[j - 1], s[j]
                if not 33 <= a <= 126 or b not in H + J:
                    continue
                for g, ok in (
                    ("G1", s[j - 1 : j].isalnum() and b == 32),
                    ("G2", b in H or s[j - 1 : j].isalnum()),
                ):
                    if ok:
                        if not hits[g] or hits[g][-1] != i:
                            hits[g].append(i)
                        count[g] += 1
        for g in hits:
            example = hits[g][0] if hits[g] else None
            sample = table[example] if example is not None else b""
            encoded = (
                source.encode(
                    sample.decode("utf-8", errors="replace"), add_special_tokens=False
                ).ids
                if sample
                else []
            )
            rows.append(
                dict(
                    source=family,
                    scope=part,
                    guard=g,
                    ids=len(ids),
                    internal_positions=sum(len(table[i]) - 1 for i in ids),
                    matching_ids=len(hits[g]),
                    matching_positions=count[g],
                    example_id=example,
                    example_hex=sample.hex(),
                    example_native_reencoding=" ".join(map(str, encoded)),
                )
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    require(tokenizers.__version__ == "0.22.2", "Requires tokenizers==0.22.2")
    save("inventory", [r for family in NAMES for r in scan(args.assets, family)], args.check)
