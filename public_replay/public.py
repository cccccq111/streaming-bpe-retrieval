"""Recreate the public inputs and verify the inventory, edge and GSM8K checks offline."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "extended_guard"))
import guard as g
import edges
import inventory


def digest(data):
    return hashlib.sha256(data).hexdigest()


def records(path):
    # Normalize transport line endings for the upstream JSONL digest only.
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    g.require(
        digest(raw) == "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
        "Unexpected GSM8K test.jsonl. Use the file linked in README.md.",
    )
    official = [json.loads(line) for line in raw.splitlines()]
    g.require(len(official) == 1319, "Official test set length")
    texts, used = [], set()
    with (ROOT / "retrieval" / "gsm8k_map.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            j = int(row["official_test_row"])
            g.require(int(row["asset_row"]) == len(texts), "Out-of-order map")
            g.require(0 <= j < len(official) and j not in used, f"Invalid test index {j}")
            used.add(j)
            text = official[j]["question"] + "\n" + official[j]["answer"]
            g.require(digest(text.encode("utf-8")) == row["utf8_sha256"], f"Test row {j}")
            texts.append(text)
    g.require(len(texts) == 1024, "GSM8K selection size")
    return texts


def prepare(tokens, test, dest):
    inputs = {k: json.loads((tokens / (k + ".json")).read_bytes()) for k in g.NAMES}
    if test is not None:
        inputs["gsm8k"] = records(test)
    buffers = {}
    for key, obj in inputs.items():
        data = json.dumps(obj, ensure_ascii=True, separators=(",", ":")).encode("ascii")
        g.require(digest(data) == g.HASHES[key], f"Unexpected compact JSON digest for {key}")
        path = dest / (key + ".json")
        g.require(not path.exists() or path.read_bytes() == data, f"Refusing to overwrite {path}")
        buffers[path] = data
    dest.mkdir(parents=True, exist_ok=True)
    for path, data in buffers.items():
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
        g.asset(dest, path.stem)
        print("Verified", path.name, digest(data), flush=True)


def replay(assets):
    texts = json.loads(g.asset(assets, "gsm8k"))
    models = {k: g.tokenizer(assets, k) for k in g.NAMES}
    counts = defaultdict(Counter)
    for src, source in models.items():
        table = g.byte_table(source)
        traits = g.classify(table)
        fragment = {k: g.cached_target(t) for k, t in models.items() if k != src}
        for text in texts:
            ids = source.encode(text, add_special_tokens=False).ids
            raw = b"".join(table[i] for i in ids)
            decoded = source.decode(ids, skip_special_tokens=False)
            g.require(raw.decode("utf-8") == decoded, "Source decoding")
            cuts = g.find_cuts(ids, traits)
            for dst, encode in fragment.items():
                gold = models[dst].encode(decoded, add_special_tokens=False).ids
                for policy, boundaries in zip(g.GUARDS, cuts, strict=True):
                    metrics = g.compare(ids, raw, boundaries, encode, gold)
                    counts[src, dst, policy].update(metrics)
        print("Compared complete GSM8K vectors from", src, flush=True)
    totals = defaultdict(Counter)
    with (ROOT / "extended_guard" / "strata.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.pop("dataset") != "all" or row.pop("group") != "gsm8k":
                continue
            key = row.pop("source"), row.pop("target"), row.pop("guard")
            got = dict(counts.pop(key))
            expected = {k: int(v) for k, v in row.items()}
            g.require(got == expected, f"{key}: {got} != {expected}")
            g.require(got["cases"] == 1024 and got["final_errors"] == 0, str(key))
            totals[key[2]].update(got)
    g.require(not counts, "Missing reference rows")
    for policy in g.GUARDS:
        c = totals[policy]
        g.require(c["cases"] == 6144, "Direction count")
        print(policy, dict(c), flush=True)
    print("Verified all 18 GSM8K rows of the native arm", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--tokens", type=Path, required=True, help="Original gpt.json, qwen.json and tulu.json"
    )
    p.add_argument("--test", type=Path, help="Official GSM8K test.jsonl")
    p.add_argument("--out", type=Path, help="Keep the compact inputs in this directory")
    p.add_argument(
        "--only", choices=("all", "prepare", "inventory", "edges", "gsm8k"), default="all"
    )
    args = p.parse_args()
    if args.only in ("all", "prepare", "gsm8k") and args.test is None:
        p.error("--test is required for the GSM8K inputs")
    if args.only == "prepare" and args.out is None:
        p.error("--only prepare needs --out")
    g.require(g.tokenizers.__version__ == "0.22.2", "Requires tokenizers==0.22.2")
    with nullcontext(args.out) if args.out is not None else TemporaryDirectory() as d:
        assets = Path(d)
        prepare(args.tokens, args.test, assets)
        if args.only in ("all", "inventory"):
            g.save("inventory", [r for k in g.NAMES for r in inventory.scan(assets, k)], True)
            print("Verified inventory.csv", flush=True)
        if args.only in ("all", "edges"):
            g.save("assumptions", edges.properties(assets), True)
            g.save("witnesses", edges.witnesses(assets), True)
            g.save("edges", edges.compare(assets), True)
            print("Verified assumptions.csv, witnesses.csv and edges.csv", flush=True)
        if args.only in ("all", "gsm8k"):
            replay(assets)


if __name__ == "__main__":
    main()
