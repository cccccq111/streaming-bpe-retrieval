# Non-overlapping report evaluation in FinQA

Because the 1,024 FinQA records draw multiple questions from 378 shared financial report pages, a standard record-level split leaves 172 of the 205 FinQA queries sharing a report page with at least one gallery candidate—and in all 1,032 corresponding query–direction pairs, the native top-1 match comes from that same page. This directory evaluates how conversion errors affect nearest-neighbor retrieval once progressively stricter document overlap is excluded (Table 4 in the main article).

## Exclusion protocols

All 205 FinQA queries, all six source–target directions (1,230 comparisons), and the five-domain gallery structure are preserved. Page, report (issuer + year), and issuer groupings are parsed directly from the metadata paths in `corpus/finqa_mapping.csv`.

| Setting | Eligible candidates | Reference gallery definition |
|---|---:|---|
| `original` | 4,146 | Full five-domain gallery and fitted TF–IDF weights |
| `mask_page` | 4,142–4,146 | Mask candidates sharing the query's report page (weights fixed) |
| `holdout_report` | 3,724 | Remove all 422 FinQA candidates sharing an issuer and year with any query, then refit weights |
| `holdout_issuer` | 3,457 | Remove all 689 FinQA candidates sharing an issuer with any query, then refit weights |

Each method and its reference use the same candidates and weights within a setting. G2 preserves every reference top ten. Scalar alignment changes the first result in 222 of 1,230 comparisons (18.05%) on the original gallery and 452 (36.75%) after masking candidates from the same page. Both global exclusions yield 463 disagreements (37.64%). Moving from report to issuer exclusion changes 196 query–direction comparisons from agreement to disagreement and 196 in the opposite direction.

## Reproduction and file guide

Run from the repository root with assertions enabled. The first command verifies all statistics offline using only the Python standard library; the second recomputes all native rankings from the rebuilt `inputs/` directory (omit `--check` to regenerate the CSV files, running `rerank.py` before `check.py`).

~~~sh
python finqa_holdout/check.py --check
python finqa_holdout/rerank.py --assets inputs --check
~~~

- `ranks.csv` stores the ordered top-10 original gallery positions (referencing `retrieval/gallery.csv`) for each method and native reference across all 4,920 setting–direction–query combinations.
- `exposure.csv` summarizes overlap prevalence at page, report, and issuer granularities and stratifies baseline disagreements by overlap status.
- `summary.csv` aggregates top-1 disagreements, top-10 overlap, candidate counts, IDF gallery sizes, and reference top-1 shifts across settings.
- `paired.csv` cross-tabulates scalar-aligned agreement/disagreement transitions between settings.
- `intervals.csv` provides 95% percentile confidence intervals (5,000 issuer-clustered bootstrap resamples over all 70 sorted issuer groups, `random.Random(197603)`, inclusive quantiles) for scalar-aligned error rates and paired percentage-point changes.
