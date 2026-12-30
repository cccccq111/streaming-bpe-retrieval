"""Rebuild all seven experiment inputs locally. Network access is opt-in."""

from pathlib import Path
import argparse, csv, hashlib, subprocess, sys, urllib.request, concurrent.futures

BASE = Path(__file__).resolve().parent


def run(script, *args):
    subprocess.run([sys.executable, "-B", str(BASE / script), *map(str, args)], check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out", required=True, type=Path, help="Output directory for seven compact JSON files"
    )
    p.add_argument(
        "--sources", required=True, type=Path, help="Upstream files, see README.md for names"
    )
    p.add_argument("--download", action="store_true", help="Retrieve missing upstream files only")
    a = p.parse_args()
    sources = a.sources.resolve()
    d = a.out.resolve()
    if sources == d:
        raise ValueError("Use separate source and output directories")
    urls = {
        "gpt.json": "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json",
        "qwen.json": "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/resolve/aa8e72537993ba99e69dfaafa59ed015b17504d1/tokenizer.json",
        "tulu.json": "https://huggingface.co/allenai/Llama-3.1-Tulu-3-8B/resolve/666943798adbde0b1aff34626007e26986a3c107/tokenizer.json",
        "test.jsonl": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
        "wiki_train.parquet": "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet",
        "finqa.upstream": "https://raw.githubusercontent.com/czyssrs/FinQA/0f16e2867befa6840783e58be38c9efb9229d742/dataset/test.json",
        "cpython.zip": "https://codeload.github.com/python/cpython/zip/refs/tags/v3.12.5",
        "go.zip": "https://codeload.github.com/golang/go/zip/refs/tags/go1.23.0",
        "tldr2.zip": "https://codeload.github.com/tldr-pages/tldr/zip/refs/tags/v2.3",
    }

    def fetch(item):
        name, link = item
        f = sources / name
        if f.exists():
            return
        if not a.download:
            raise FileNotFoundError(str(f))
        print("Downloading", name, flush=True)
        with urllib.request.urlopen(link, timeout=180) as r:
            buf = r.read()
        if not buf:
            raise ValueError("Empty upstream file " + name)
        with f.open("xb") as stream:
            stream.write(buf)

    sources.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(fetch, urls.items()))
    run(
        "public_replay/public.py",
        "--only",
        "prepare",
        "--tokens",
        sources,
        "--test",
        sources / "test.jsonl",
        "--out",
        d,
    )
    run("corpus/build_corpora.py", "--source-dir", sources, "--out", d)
    run("panel/build_panel.py", "--source-dir", sources, "--out", d)
    entries = list(csv.DictReader((BASE / "assets_manifest.csv").read_text("utf-8").splitlines()))
    if len(entries) != 7:
        raise ValueError("Wrong input count")
    for row in entries:
        b = (d / row["filename"]).read_bytes()
        if len(b) != int(row["bytes"]) or hashlib.sha256(b).hexdigest() != row["sha256"]:
            raise ValueError(row["filename"])
    print("All seven inputs verified.")


if __name__ == "__main__":
    main()
