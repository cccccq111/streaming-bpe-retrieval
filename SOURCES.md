# Reconstructing the inputs

The [rebuild script](rebuild.py) reads the following files from the folder supplied with `--sources`. The links point to the locations used by the script.

| File in `upstream/` | Source |
|---|---|
| `gpt.json` | [GPT-2 tokenizer](https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json) |
| `qwen.json` | [Qwen2.5-3B-Instruct tokenizer](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/resolve/aa8e72537993ba99e69dfaafa59ed015b17504d1/tokenizer.json) |
| `tulu.json` | [Llama-3.1-Tulu-3-8B tokenizer](https://huggingface.co/allenai/Llama-3.1-Tulu-3-8B/resolve/666943798adbde0b1aff34626007e26986a3c107/tokenizer.json) |
| `test.jsonl` | [GSM8K test split](https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl) |
| `wiki_train.parquet` | [WikiText-2 raw training split](https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet) |
| `finqa.upstream` | [FinQA test split](https://raw.githubusercontent.com/czyssrs/FinQA/0f16e2867befa6840783e58be38c9efb9229d742/dataset/test.json) |
| `cpython.zip` | [CPython 3.12.5](https://codeload.github.com/python/cpython/zip/refs/tags/v3.12.5) |
| `go.zip` | [Go 1.23.0](https://codeload.github.com/golang/go/zip/refs/tags/go1.23.0) |
| `tldr2.zip` | [tldr-pages 2.3](https://codeload.github.com/tldr-pages/tldr/zip/refs/tags/v2.3) |

## From source files to records

| Rebuilt file in `inputs/` | Records | Selection |
|---|---:|---|
| `wiki.json` | 2,048 | [WikiText row mapping](corpus/wiki_mapping.csv) |
| `gsm8k.json` | 1,024 | [GSM8K question and worked solution indices](retrieval/gsm8k_map.csv) |
| `finqa.json` | 1,024 | [FinQA record and page mapping](corpus/finqa_mapping.csv) |
| `panel.json` | 1,318 | [384 Python files, 384 Go files, 320 command pages and 230 generated test cases](panel/manifest.csv) |

The three other outputs are `gpt.json`, `qwen.json` and `tulu.json`. The tokenizer JSON is parsed and compactly serialized before hashing. Keep `upstream/` and `inputs/` separate. The tokenizer files have the same names in both directories.

The GSM8K link tracks the upstream branch. The [preparation code](public_replay/public.py) verifies the test split after line-ending normalization. The [manifest](assets_manifest.csv) records byte counts and SHA-256 digests for all seven rebuilt files. If a check fails, inspect the source revision and file contents before proceeding.

## FinQA page labels

The [page gallery](page_retrieval/gallery.csv) contains identifiers and digests. The [question map](page_retrieval/queries.csv) links each question to its source page. The [ranking file](page_retrieval/ranks.csv) records ten ordered gallery positions per method and query–direction pair. To verify the split against the original question and table fields, run the following command after reconstruction.

~~~sh
python page_retrieval/page.py --assets inputs --upstream upstream/finqa.upstream --check
~~~

The page label records provenance. Another page could also contain relevant information.
