# Strict pre-final early release analysis

This directory verifies that rule G2's high early-release coverage holds even under the stricter metric that excludes any cut triggered on the final arriving token ID. Run from the repository root with Python 3.10+, `tokenizers==0.22.2`, and the rebuilt `inputs/` directory (omit `--check` to regenerate `prefinal.csv`; set `SUPPLEMENT_ROOT` only if running a standalone copy):

~~~sh
python prefinal/prefinal.py --assets inputs --check
~~~

## Method and columns

For every native source stream (16,242 streams across 5,414 documents and three source tokenizers), the script runs G0 and G2 alongside an independent reference implementation of both boundary tests, verifying identical cut indices, byte offsets, and totals against `domain_study/`. With $n$ source IDs, standard early release counts cuts detected before end-of-stream (including push $n$), while strict pre-final release requires detection strictly prior to push $n$ (neither includes the final flush):

- `cuts` and `strict_cuts`: total detected boundaries (standard vs. strictly pre-final).
- `early_bytes` and `strict_bytes`: cumulative byte offsets of the final qualifying cut per stream, divided by `source_bytes` for pooled percentages.
- `active`, `strict_active`, and `first_by_half`: streams with at least one qualifying cut (standard, strictly pre-final, or by arrival $\lfloor n/2 \rfloor$).

## Key results

Even when releases on the final arriving ID are excluded entirely, G2 releases **30,632,419 of 30,863,103 source bytes (99.25%)** across all 5,414 documents—and **30,605,095 of 30,778,739 bytes (99.44%)** across all 5,184 real-world documents—compared with 30,000,698 bytes (97.21%) for G0.
