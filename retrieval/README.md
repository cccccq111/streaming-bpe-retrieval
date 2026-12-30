# Cross-vocabulary TF–IDF nearest-neighbor retrieval

This directory reproduces Table 3 and the accompanying retrieval sensitivity checks in the main article, measuring exact ranking preservation relative to native full-document target conversion across all five real-world domains (WikiText-2, GSM8K, FinQA, source code, and multilingual command pages).

## Benchmark setup

Within each of the five domains, records are ordered deterministically by the SHA-256 digest of `PAA-retrieval-v1/<group>/<index>` (where the fixed UTF-8 hash salt `PAA-retrieval-v1/` is retained verbatim to preserve bit-for-bit split reproducibility). Every fifth document (indices 0, 5, 10, ...) forms the query set (1,038 queries total), and the remaining 4,146 documents form the gallery; no decoded query matches any gallery document identically.

For each of the six source–target directions, the gallery is indexed by exact full-document conversion into the target vocabulary. Each target token ID with count $c$ and gallery document frequency $f$ across $N$ gallery documents receives TF–IDF weight $c\,[1 + \ln((N + 1)/(f + 1))]$ (with query-only IDs assigned $f = 0$). Vectors are L2-normalized and ranked by cosine similarity in double precision with deterministic gallery-order tie breaking (zero first-place ties occur).

We compare **Per ID** (`per_id`), **Scalar** (`aligned`), and **G2** against the native reference ranking (companion controls `All 564` and non-overlapping FinQA exclusions live in `../online/all_pairs_search.csv` and `../finqa_holdout/`). Across all 6,228 query–direction evaluations, G2 reproduces every query vector and ordered top-10 ranking with zero errors, whereas Per ID and Scalar alter 1,261 (20.25%) and 1,190 (19.11%) top-1 nearest neighbors, respectively.

## Files and additional checks

- `gallery.csv` and `top10.csv` map zero-based gallery positions and store the ordered top-10 reference (`ref1`–`ref10`) and method (`rank1`–`rank10`) rankings.
- `queries.csv` logs per-query vector/feature exactness, top-1 disagreements, and top-10 set overlap; `summary.csv` aggregates by domain and direction.
- `intervals.csv` provides 95% paired bootstrap confidence intervals (5,000 within-domain query resamples, `seed = 67203`).
- `question_only.csv` evaluates shortening the 205 GSM8K queries to questions alone (with worked solutions removed) against the fixed gallery, showing Scalar top-1 disagreement at 134/1,230 (10.89%, vs. 318/1,230 or 25.85% with full solutions) and 0/1,230 for G2 (`seed = 233907`).
- `public_subset.py` and `public_*.csv` evaluate the three-corpus subset (WikiText-2, GSM8K, and FinQA: 820 queries over 3,276 gallery documents), showing 789/4,920 (16.04%) Scalar top-1 disagreements and 0/4,920 for G2.
- `versions.json` pins the exact Python, NumPy, SciPy, and Tokenizers versions.

## Reproduction commands

Run offline verification (Python standard library only) from the repository root, or rerun full native scoring from the rebuilt inputs (omit `--check` to regenerate CSV outputs):

~~~sh
python retrieval/check.py --check
python retrieval/verify_ranks.py
python retrieval/retrieve.py --assets inputs --check
python retrieval/public_subset.py --assets inputs --check
~~~
