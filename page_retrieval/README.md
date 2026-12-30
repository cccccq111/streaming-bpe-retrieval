# Ground-truth FinQA source-page retrieval (Table 5)

This directory evaluates whether cross-vocabulary conversion errors reduce actual ground-truth document recovery—using all 1,024 FinQA questions alone as queries to retrieve their recorded source report pages from a deduplicated gallery of all 378 distinct financial report pages across all six source–target directions (6,144 searches).

## Reproduction

Run from the repository root with Python assertions enabled. Use Python 3.10+ for offline checks and the pinned Python 3.13 environment for native experiments. The first command runs completely offline using only the Python standard library; the second reruns tokenization and cosine ranking from the rebuilt inputs; the third additionally verifies every page/question split directly against the pinned [upstream FinQA test JSON](https://raw.githubusercontent.com/czyssrs/FinQA/0f16e2867befa6840783e58be38c9efb9229d742/dataset/test.json):

```sh
python page_retrieval/check.py
python page_retrieval/page.py --assets inputs --check
python page_retrieval/page.py --assets inputs --upstream upstream/finqa.upstream --check
```

The tested native environment uses `tokenizers==0.22.2`, `numpy==2.4.1`, and `scipy==1.17.0` with sibling folders `corpus/`, `extended_guard/`, and `retrieval/` (pass `--data /path/to/supplement` if relocating). Omitting `--check` regenerates all five CSV files in this directory.

## Query and gallery protocol

1. Each of the 1,024 FinQA records is matched to `corpus/finqa_mapping.csv` by zero-based row index and verified by UTF-8 SHA-256 digest. Its source page ID is the complete upstream path (issuer, year, and PDF page).
2. Splitting on the final LF byte separates the report page (report text plus tab-joined table rows, with no answer field) from the question string. Cross-checking against the upstream FinQA JSON confirms exact byte-for-byte agreement for every record.
3. Deduplicating by page ID produces 378 unique candidate pages (sorted lexicographically for stable zero-based gallery indices). All 1,024 questions are distinct ASCII strings (30–252 bytes), and no complete question appears verbatim in any gallery page.

## Ranking results

The 378-page gallery is indexed by exact full conversion for each of the six source–target directions, weighting target IDs by `c * (1 + ln(379 / (1 + f)))`, L2-normalizing, and ranking by cosine similarity with gallery-order tie breaking (zero ties occur at rank 1 or rank 10). Only query conversion varies across methods. Because all 1,024 questions are single-line ASCII strings without line breaks, Scalar matches Per ID and All 564 matches G2, isolating the retrieval impact of arbitrary token-boundary splitting (complementing the line-break byte-expansion tests in `online/`).

| Query conversion | Source page at rank 1 | Source page in top 10 | Changed rank-1 vs. reference |
| --- | ---: | ---: | ---: |
| Reference, G2, or All 564 | 2,098 (34.15%) | 4,302 (70.02%) | 0 |
| Per ID or Scalar | 1,783 (29.02%) | 3,930 (63.96%) | 1,476 (24.02%) |

Across all 6,144 question–direction searches, G2 preserves the exact top-10 ranking and hit rates of full conversion, whereas Per ID loses 315 net rank-1 hits (400 lost the true source page, 85 brought it to rank 1, and 991 switched between two non-source pages). Paired bootstrap resampling across all 100 issuers (5,000 draws in lexicographic issuer order, `random.Random(197603)`, inclusive 2.5th/97.5th percentiles) confirms a paired advantage for G2 of **+5.13 percentage points at rank 1** (95% CI 4.07 to 6.19) and **+6.05 percentage points at rank 10** (95% CI 4.97 to 7.10), peaking in Qwen-to-GPT-2 (389 vs. 247 top-1 hits).

## Archived files

- `gallery.csv` — zero-based positions, page IDs, byte lengths, and SHA-256 digests of the 378 candidate pages.
- `queries.csv` — benchmark rows, ground-truth source page IDs, separator offsets, question byte lengths, and digests (no raw third-party text is redistributed).
- `ranks.csv` — all 30,720 method-level trials, including ordered top-10 gallery indices, SHA-256 digests of target ID vectors serialized as little-endian unsigned 32-bit integers, feature-equality flags, and tie indicators.
- `summary.csv` — per-direction and pooled top-1/top-10 hit counts and ordered top-10 changes (Table 5).
- `intervals.csv` — pooled hit rates and 100-issuer clustered 95% bootstrap confidence intervals.
