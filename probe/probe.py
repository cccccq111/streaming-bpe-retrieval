"""Independent HF check of a conservative source-ID cut and two controls."""

import argparse
import csv
import hashlib
import io
import itertools
import json
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import tokenizers

HERE = Path(__file__).resolve().parent
NAMES = ("gpt", "qwen", "tulu")
CORPORA = ("wiki", "gsm8k", "finqa", "panel")
HASHES = {
    "gpt": "c516111490f1b58a3a3d7ade16ed83b353c1461019744f40ca69f04af0ac3f90",
    "qwen": "42be216ffd749e945f200539249ebdbc7148fb4089e1b4d34b5cf44ea82ca434",
    "tulu": "89aae1b26b7e2950492e4336db4021bdea0b95f1e19f784ad58f2d2900efce91",
    "wiki": "aa35fae1521b2f7561009c106cc1b9b3d5d76e8bb3c9b4d87cca763b47ea4abe",
    "gsm8k": "c60e8ffffcf80bc639d43745c9cf9da4eab2789b791246d35b7f866fd79806eb",
    "finqa": "0c70b7d6e6dad332e7879e6d282362a8070f0ba93159532791d39b757c831aaa",
    "panel": "661711d34f2b0f9b6d46ce824764174926cdf1e5827f54a39d93f93fe2c3a465",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def asset(root, key):
    raw = (root / (key + ".json")).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == HASHES[key], f"Wrong asset: {key}")
    return raw


def tokenizer(root, key):
    raw = asset(root, key)
    for lit in json.loads(raw)["added_tokens"]:
        require(
            " " not in lit["content"]
            and not lit["lstrip"]
            and not lit["rstrip"]
            and not lit["single_word"],
            "Literal policy outside the guard",
        )
    return tokenizers.Tokenizer.from_str(raw.decode("utf-8"))


def byte_table(tok):
    # Invert the ByteLevel alphabet. All added tokens in these snapshots are ASCII.
    plain = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    escapes = iter(range(256, 512))
    reverse = {chr(i if i in plain else next(escapes)): i for i in range(256)}
    table = [None] * tok.get_vocab_size(with_added_tokens=True)
    for symbol, i in tok.get_vocab(with_added_tokens=True).items():
        table[i] = bytes(reverse[c] for c in symbol)
    require(all(table), "Unexpected empty spelling")
    return table


def synthetic(tok, table):
    # Force splits of multi-byte scalars, whitespace runs and literal strings.
    bodies = [
        "\n\n",
        "\r\n",
        "'s",
        "\t  ",
        "123456",
        "é",
        "👩‍💻",
        "中",
        "क",
        "e\u0301",
        "a\u0315\u0300",
        "\u1100\u1161",
        "<|endoftext|>",
        "<|im_start|>",
        "<|begin_of_text|>",
        "<pad>",
    ]
    tails = [
        "",
        "s",
        "'ve",
        "1234",
        "\n",
        "  z",
        "\r\nQ",
        "\u0300",
        "\u0315\u0300",
        "xé",
        "中文",
        "🚀",
        "<|endoftext|>",
        "<|im_start|>",
        "<|eot_id|>",
        "<pad>",
    ]
    one = {b[0]: i for i, b in enumerate(table) if len(b) == 1}
    require(len(one) == 256, "Missing byte IDs")

    def split(s):
        return [one[b] for b in s.encode("utf-8")]

    def whole(s):
        ids = tok.encode(s, add_special_tokens=False).ids
        require(len(ids) == 1 and table[ids[0]] == s.encode(), "Missing anchor")
        return ids

    head = split("X") + whole(" a") + whole(" test")
    middle = split("9") + whole(" next")
    for body, tail in itertools.product(bodies, tails):
        yield head + split(body) + middle + split(tail)


class Probe:
    def __init__(self, source, table, target):
        self.source, self.table, self.target = source, table, target
        # Both endpoints depend only on one source ID each. A cut is tested
        # after arrival of the first complete ID on the right.
        self.left = [x[-1:].isalnum() for x in table]
        self.right = [x[:1] == b" " and x[1:2].isalpha() for x in table]

        @lru_cache(maxsize=65536)
        def singleton(i):
            return self.native(table[i].decode("utf-8", errors="replace"))

        self.singleton = singleton

    def native(self, s):
        return self.target.encode(s, add_special_tokens=False).ids

    def run(self, cases, every_prefix):
        count = Counter()
        for ids in cases:
            pieces = [self.table[i] for i in ids]
            raw = b"".join(pieces)
            text = raw.decode("utf-8")  # Only the intermediate prefixes may be incomplete.
            require(
                self.source.decode(ids, skip_special_tokens=False) == text,
                "Source decoder disagrees",
            )
            gold = self.native(text)
            count.update(
                cases=1,
                source_ids=len(ids),
                source_bytes=len(raw),
                internal_seams=max(len(ids) - 1, 0),
            )
            unsafe, aligned, committed = [], [], []
            start = last = cuts = splits = 0
            for j, i in enumerate(ids):
                unsafe.extend(self.singleton(i))
                # Because the whole stream is valid UTF-8, a seam is internal to
                # a scalar exactly when the next byte is a continuation byte.
                if j + 1 < len(ids) and 128 <= pieces[j + 1][0] <= 191:
                    splits += 1
                else:
                    if j == start:
                        aligned.extend(self.singleton(i))
                    else:
                        aligned.extend(self.native(b"".join(pieces[start : j + 1]).decode("utf-8")))
                    start = j + 1
                if j and self.left[ids[j - 1]] and self.right[i]:
                    cuts += 1
                    if j - last == 1:
                        committed.extend(self.singleton(ids[last]))
                        count.update(early_singletons=1, early_singleton_bytes=len(pieces[last]))
                    else:
                        committed.extend(self.native(b"".join(pieces[last:j]).decode("utf-8")))
                    last = j
                if every_prefix:
                    prefix = self.source.decode(ids[: j + 1], skip_special_tokens=False)
                    prefix_gold = self.native(prefix)
                    pending = b"".join(pieces[last : j + 1]).decode("utf-8", errors="replace")
                    active = bool(committed)
                    count.update(
                        prefix_checks=1,
                        checks_with_prior_output=int(active),
                        committed_prefix_errors=int(committed != prefix_gold[: len(committed)]),
                        preview_errors=int(committed + self.native(pending) != prefix_gold),
                    )
            final = committed + self.native(b"".join(pieces[last:]).decode("utf-8"))
            count.update(
                cuts=cuts,
                cases_with_cut=int(cuts > 0),
                split_scalar_seams=splits,
                cases_with_split_scalar=int(splits > 0),
                per_id_errors=int(unsafe != gold),
                aligned_errors=int(aligned != gold),
                guarded_errors=int(final != gold),
                per_id_errors_without_splits=int(not splits and unsafe != gold),
            )
        return dict(count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument(
        "--check", action="store_true", help="Regenerate in memory and compare to saved results"
    )
    args = parser.parse_args()
    require(tokenizers.__version__ == "0.22.2", "Requires tokenizers==0.22.2")
    models = {k: tokenizer(args.assets, k) for k in NAMES}
    corpora = {k: json.loads(asset(args.assets, k)) for k in CORPORA}
    records, totals = [], {}
    for src in NAMES:
        model = models[src]
        table = byte_table(model)
        probes = {k: Probe(model, table, t) for k, t in models.items() if k != src}
        for name in (*CORPORA, "synthetic"):
            if name == "synthetic":
                cases = list(synthetic(model, table))
            else:
                cases = [
                    model.encode(x["text"] if name == "panel" else x, add_special_tokens=False).ids
                    for x in corpora[name]
                ]
            for dst, probe in probes.items():
                result = probe.run(cases, name == "synthetic")
                records.append(dict(source=src, target=dst, workload=name, **result))
                totals.setdefault(
                    "synthetic" if name == "synthetic" else "archived", Counter()
                ).update(result)
                print(
                    src,
                    dst,
                    name,
                    result["cases"],
                    result["per_id_errors"],
                    result["aligned_errors"],
                    result["guarded_errors"],
                    flush=True,
                )
            del cases
    data = dict(hf_tokenizers=tokenizers.__version__, sha256=HASHES, totals=totals, records=records)
    buf = io.StringIO()
    fields = list(dict.fromkeys(k for r in records for k in r))
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    for name, text in [
        ("probe.csv", buf.getvalue()),
        ("probe.json", json.dumps(data, indent=2) + "\n"),
    ]:
        if args.check:
            require((HERE / name).read_text(encoding="utf-8") == text, f"Mismatch: {name}")
        else:
            (HERE / name).write_bytes(text.encode("utf-8"))
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
