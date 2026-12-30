"""Reconstruct the WikiText-2 and FinQA benchmark arrays from pinned public inputs."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
URL = {
    "wiki": "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet",
    "finqa": "https://raw.githubusercontent.com/czyssrs/FinQA/0f16e2867befa6840783e58be38c9efb9229d742/dataset/test.json",
}
FILE = {"wiki": "wiki_train.parquet", "finqa": "finqa.upstream"}
INPUT = {
    "wiki": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    "finqa": "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc",
}
OUTPUT = {
    "wiki": "aa35fae1521b2f7561009c106cc1b9b3d5d76e8bb3c9b4d87cca763b47ea4abe",
    "finqa": "0c70b7d6e6dad332e7879e6d282362a8070f0ba93159532791d39b757c831aaa",
}
SIZE = {"wiki": (36718, 2048), "finqa": (1147, 1024)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read_input(name, source_dir):
    if source_dir is None:
        with urlopen(URL[name], timeout=120) as response:
            raw = response.read()
    else:
        raw = (source_dir / FILE[name]).read_bytes()
    require(digest(raw) == INPUT[name], "Changed upstream file for " + name)
    if name == "wiki":
        import pyarrow.parquet as pq

        texts = pq.read_table(io.BytesIO(raw), columns=["text"])["text"].to_pylist()
        pages = [""] * len(texts)
    else:
        source = json.loads(raw)
        texts = [
            "\n".join(
                r["pre_text"]
                + ["\t".join(row) for row in r["table"]]
                + r["post_text"]
                + [r["qa"]["question"]]
            )
            for r in source
        ]
        pages = [r["filename"] for r in source]
    require(len(texts) == SIZE[name][0], "Unexpected upstream row count")
    return texts, pages


def rebuild(name, source_dir, out):
    texts, pages = read_input(name, source_dir)
    positions = {}
    for j, text in enumerate(texts):
        positions.setdefault(text, []).append(j)
    selected = []
    ambiguous = 0
    with (HERE / (name + "_mapping.csv")).open(encoding="utf-8", newline="") as handle:
        for i, row in enumerate(csv.DictReader(handle)):
            index = int(row["representative_row"])
            require(i == int(row["benchmark_row"]) and 0 <= index < len(texts), "Index mismatch")
            text = texts[index]
            matches = positions[text]
            require(
                matches == list(map(int, row["all_matching_rows"].split()))
                and index == min(matches),
                f"Candidate rows differ at {name} {i}",
            )
            require(all(pages[j] == row["finqa_page"] for j in matches), "Report-page mismatch")
            require(
                row["text_sha256"] == digest(text.encode("utf-8")), f"Changed text at {name} {i}"
            )
            ambiguous += len(matches) > 1
            selected.append(text)
    require(len(selected) == len(set(selected)) == SIZE[name][1], "Incorrect selection")
    payload = json.dumps(selected, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    require(digest(payload) == OUTPUT[name], "Final byte digest differs for " + name)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        path = out / (name + ".json")
        if path.exists():
            require(
                path.read_bytes() == payload,
                "Refusing to overwrite a different file at " + str(path),
            )
        else:
            with path.open("xb") as handle:
                handle.write(payload)
    print(
        f"{name}: {len(selected)} verified strings, {ambiguous} nonunique upstream rows, SHA-256 {digest(payload)}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    method = parser.add_mutually_exclusive_group(required=True)
    method.add_argument("--download", action="store_true", help="Read only the pinned public files")
    method.add_argument("--source-dir", type=Path, help="Offline directory with upstream files")
    parser.add_argument("--only", choices=tuple(URL), help="Build just one dataset")
    parser.add_argument(
        "--out", type=Path, help="Write verified arrays here. Omit for a dry verification"
    )
    args = parser.parse_args()
    for key in [args.only] if args.only else URL:
        rebuild(key, args.source_dir, args.out)
