# Streaming buffering, All 564 control, and byte-expansion exposure

This directory supports Table 1, Fig. 1, the All 564 column of Table 3, and the full-workload Qwen–Tulu byte-expansion experiment in *Preserving document rankings in streaming conversion between byte-pair tokenizers*, along with executable checks for the illustrative examples and one-ID lookahead for G0.

## Streaming boundary rules and metrics

Upon each arriving source ID, the converter inspects the boundary immediately preceding that ID. If the boundary is accepted, the pending span is emitted immediately and the arriving ID starts a new span; otherwise, the arriving ID extends the pending span. After each update (and prior to end-of-stream), we record the retained raw source bytes—covering all 8,763,946 arrivals across 16,242 source streams.

| Rule | Accepted boundary condition |
|---|---|
| `G0` | ASCII alphanumeric byte followed by space + ASCII letter, with both the space and letter inside the arriving ID |
| `G1` | ASCII alphanumeric byte followed by space |
| `G2` | Graphic ASCII byte (33–126) followed by space, TAB, VT, or FF, or ASCII alphanumeric byte followed by CR or LF (the maximal 500-pair common rule $R$) |
| `All564` | Graphic ASCII byte (33–126) followed by any of the six ASCII whitespace bytes above (all 564 pairs in $U$) |

All 564 (`All564` in CSV files) adds the 64 punctuation–line-break pairs in $P \times L$, which are valid for GPT-2 but unsafe for Qwen and Tulu.

## Key files and results

- `streams.csv` records per-stream cut counts, early byte totals, and peak pending bytes for all 16,242 streams across all four rules.
- `pending.csv` and `arrival_summary.csv` summarize the pending-byte distribution over all 8,763,946 arrivals. Expanding from G0 to G2 reduces the 95th percentile nearly sevenfold (from 298 B to 43 B, vs. 130 B for G1 and 34 B for unsafe All 564) and the 99th percentile tenfold (from 1,208 B to 120 B). Figure 1 plots the empirical complementary cumulative distributions over arrivals (panel a) and per-stream peaks (panel b).
- `all_pairs.csv` summarizes native-input All 564 performance across all 32,484 directed conversions: 6,558 cases gain an extra cut and 6,318 produce incorrect target vectors (every exposed GPT-2-to-Qwen and GPT-2-to-Tulu case fails).
- `all_pairs_search.csv` evaluates All 564 on all 6,228 retrieval comparisons (referencing `retrieval/gallery.csv` and `retrieval/top10.csv`), showing 165 top-1 errors and 1,069 ordered top-10 errors—all from GPT-2—against zero errors for G2.
- `expanded.csv` and `expanded_search.csv` evaluate the paired byte-expansion experiment between Qwen and Tulu (10,828 conversion comparisons and 2,076 retrieval comparisons). While All 564 has zero errors natively between Qwen and Tulu, expanding the exact same documents into single-byte IDs exposes hidden unsafe pairs and causes 6,318 conversion errors (58.35%) and 1,256 erroneous query vectors (165 top-1 ranking changes). Rule G2 preserves bit-for-bit identical cut offsets, zero conversion errors, and exact rankings before and after expansion.
- `lookahead.csv` evaluates a one-ID lookahead extension of G0 on the 288-document balanced sample, confirming that peeking one ID ahead recovers all 124,989 G0-eligible positions across both native and fully expanded inputs.

## Verification commands

Run offline verification from the repository root (standard library only):

~~~sh
python online/check.py
~~~

With the pinned packages installed and `inputs/` reconstructed, rerun all native computations (pass `--workers 1` to `arrivals.py` for single-process execution; omit `--check` to regenerate CSV files):

~~~sh
python online/examples.py --assets inputs --check
python online/arrivals.py --assets inputs --check
python online/nearest.py --assets inputs --check
python online/expose.py --assets inputs --check
~~~
