# Deterministic reconstruction of WikiText-2 and FinQA

The mapping files `wiki_mapping.csv` and `finqa_mapping.csv` reconstruct all 2,048 WikiText-2 and 1,024 FinQA benchmark strings byte-for-byte directly from public upstream releases without redistributing third-party text. FinQA reconstruction uses only the Python 3.10+ standard library; WikiText-2 additionally uses PyArrow (tested with 26.0.0).

```sh
python -m pip install pyarrow
python corpus/build_corpora.py --download --out inputs
```

Omit `--out` to verify the reconstructed arrays in memory, or pass `--only finqa` / `--only wiki` to rebuild a single corpus. For offline execution, replace `--download` with `--source-dir PATH` containing:

- `wiki_train.parquet` — [WikiText-2 raw training Parquet](https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet), read verbatim from the `text` column;
- `finqa.upstream` — [FinQA test JSON](https://raw.githubusercontent.com/czyssrs/FinQA/0f16e2867befa6840783e58be38c9efb9229d742/dataset/test.json), joining table cells with tabs and concatenating pre-text entries, table rows, post-text entries, and the question with single line feeds.

Each CSV indexes upstream rows zero-based (Parquet rows for WikiText-2, JSON array entries for FinQA). For the 37 WikiText-2 strings and 8 FinQA strings that appear identically in multiple upstream rows, `all_matching_rows` lists the matching indices and `representative_row` gives the lowest index (all tied FinQA records map to the same financial report page).

`build_corpora.py` verifies upstream file digests, every individual UTF-8 string, and the final SHA-256 digests of both compact JSON outputs, refusing to overwrite existing files whose contents differ. Upstream attribution and license terms are maintained by the [Salesforce WikiText dataset card](https://huggingface.co/datasets/Salesforce/wikitext) and the [FinQA repository](https://github.com/czyssrs/FinQA).
