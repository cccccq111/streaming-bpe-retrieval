"""Verify snapshot assumptions, finite continuation cases and line counterexamples."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path

sys.dont_write_bytecode = True
from guard import NAMES, H, J, asset, byte_table, require, save, tokenizer, tokenizers


def properties(assets):
    rows = []
    w = "".join(map(chr, H + J))
    whitespace = tokenizers.pre_tokenizers.Split(tokenizers.Regex(r"\s"), behavior="removed")
    require(not whitespace.pre_tokenize_str(w), "Separator outside regex whitespace")
    for name in NAMES:
        cfg = json.loads(asset(assets, name))
        literals = cfg["added_tokens"]
        require(cfg.get("truncation") is None and cfg.get("padding") is None, "Output edits")
        require(cfg["model"].get("dropout") is None, "Stochastic model")
        require(cfg["normalizer"] == ({"type": "NFC"} if name == "qwen" else None), "Normalizer")
        for token in literals:
            require(not any(token[k] for k in ("single_word", "lstrip", "rstrip")), "Flags")
            require(name != "qwen" or not token["normalized"], "Normalized literal")
            require(not set(token["content"]).intersection(w), "Whitespace in literal")
        rows.append(
            dict(
                target=name,
                literals=len(literals),
                whitespace_literals=0,
                normalized_literals=sum(t["normalized"] for t in literals),
                normalizer="NFC" if name == "qwen" else "identity",
                scanned_nonascii_scalars="",
                ascii_separator_noninitial_leaf="",
                ascii_separator_initial_nfc_composite="",
                any_ascii_noninitial_leaf="",
            )
        )
        if name == "qwen":
            nfd = tokenizers.normalizers.NFD().normalize_str
            nfc = tokenizer(assets, name).normalizer.normalize_str
            count = back = forward = ascii_back = 0
            for i in range(128, 0x110000):
                if 0xD800 <= i <= 0xDFFF:
                    continue
                c = chr(i)
                leaves = nfd(c)
                count += 1
                back += any(ch in w for ch in leaves[1:])
                ascii_back += any(ch.isascii() for ch in leaves[1:])
                forward += leaves[0] in w and nfc(c) == c
            require(count == 1111936 and back == forward == ascii_back == 0, "Composition")
            rows[-1].update(
                scanned_nonascii_scalars=count,
                ascii_separator_noninitial_leaf=back,
                ascii_separator_initial_nfc_composite=forward,
                any_ascii_noninitial_leaf=ascii_back,
            )
    return rows


def compare(assets):
    # All contexts use byte IDs. Each target has an independent source whose
    # native decoder interprets all partial and malformed byte sequences.
    before = (b"", b"fo", b"12", b"'", b"\n ", b"!!!", b"\xe2\x82", b"<|endoftext|")
    after = (
        b"",
        b" \t ",
        b"\r\nx",
        b"a",
        b"a\xcc\x80",
        b"\xcc\x80",
        b"\xcc",
        b"\x80",
        b"\xf0\x90\x80",
        b"\x80\x80C",
        b"<|endoftext|>",
        b"1",
        b"'s",
    )
    records = []
    for dst in NAMES:
        src = "qwen" if dst == "gpt" else "gpt"
        source, target = tokenizer(assets, src), tokenizer(assets, dst)
        byte = {s[0]: i for i, s in enumerate(byte_table(source)) if len(s) == 1}

        @lru_cache(maxsize=8192)
        def full(raw):
            text = source.decode([byte[v] for v in raw], skip_special_tokens=False)
            return target.encode(text, add_special_tokens=False).ids

        totals = defaultdict(Counter)
        for x, y, prefix, tail in product(range(33, 127), H + J, before, after):
            a, b = prefix + bytes([x]), bytes([y]) + tail
            alnum = bytes([x]).isalnum()
            if alnum and y == 32:
                region = "G1"
            elif y in H or alnum:
                region = "G2_minus_G1"
            else:
                region = "vetoed_punctuation_line"
            left = full(a)
            gold = full(a + b)
            totals[region].update(
                checks=1,
                empty_tail=int(not tail),
                prefix_errors=int(gold[: len(left)] != left),
                vector_errors=int(left + full(b) != gold),
            )
        for region, counts in totals.items():
            records.append(
                dict(
                    source=src,
                    target=dst,
                    region=region,
                    **counts,
                    bang_lf_full=" ".join(map(str, full(b"!\n"))),
                    bang_lf_split=" ".join(map(str, full(b"!") + full(b"\n"))),
                )
            )
        print(dst, dict(totals), flush=True)
    return records


def witnesses(assets):
    """One complete-vector obstruction per excluded cell for each of two targets."""
    source = tokenizer(assets, "gpt")
    byte = {s[0]: i for i, s in enumerate(byte_table(source)) if len(s) == 1}
    records = []
    for dst in ("qwen", "tulu"):
        target = tokenizer(assets, dst)

        def encode(raw):
            text = source.decode([byte[b] for b in raw], skip_special_tokens=False)
            return target.encode(text, add_special_tokens=False).ids

        def join(ids):
            return " ".join(map(str, ids))

        for x in range(33, 127):
            a = bytes([x])
            if a.isalnum():
                continue
            for b in (b"\r\n\t\r\n", b"\n \n"):
                left, right, full = encode(a), encode(b), encode(a + b)
                require(full != left + right, "No witness for this excluded cell")
                records.append(
                    dict(
                        source="gpt",
                        target=dst,
                        left_hex=a.hex(),
                        first_right_hex=b[:1].hex(),
                        remaining_hex=b[1:].hex(),
                        full_ids=join(full),
                        left_ids=join(left),
                        right_ids=join(right),
                        preserved_left=int(full[: len(left)] == left),
                    )
                )
    require(len(records) == 128, "Expected 64 obstructions for each of two targets")
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    require(tokenizers.__version__ == "0.22.2", "Requires tokenizers==0.22.2")
    save("assumptions", properties(args.assets), args.check)
    save("witnesses", witnesses(args.assets), args.check)
    save("edges", compare(args.assets), args.check)
