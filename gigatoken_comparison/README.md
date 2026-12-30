# Space-based document splitting and exact restarts

This experiment independently reimplements the range-selection behavior of Gigatoken 0.9.0 at revision 0d9765fa7312af7534535e6315a5c49d74807b2a, [safe_split_ranges, lines 603–658](https://github.com/marcelroed/gigatoken/blob/0d9765fa7312af7534535e6315a5c49d74807b2a/src/pretokenize/mod.rs#L603-L658). The name Gigatoken in the CSV files refers to that selection policy. We did not run the official Rust implementation or measure the speed of its tokenizer. This is a comparison of cut locations on common inputs using the same native target encoders throughout.

## Protocol

Each of 5,414 inputs gives three native source streams, each with two target directions. For each source we recover the exact source-decoded UTF-8 bytes, including any normalization, and check that expansion into single-byte IDs decodes to the same text. Each native stream and its byte-expanded counterpart are paired.

For a minimum distance d in 1, 64, 256, 1024 or 10000 bytes, each policy selects the first eligible offset at least d bytes after the preceding cut (starting from zero). The final residual span can be shorter. These are experimental settings. No default chunk size is assumed. The one-byte setting admits every eligible cut and is the principal control for the streaming experiment.

- Gigatoken chooses an ASCII space preceded by an ASCII alphanumeric and followed by an ASCII letter. The offset is immediately before that space. We enumerate all such positions in the complete decoded byte string and independently check that every position lies between source IDs. The original function also excludes boundaries crossing added tokens or absorbing right-hand whitespace. The shared loader verifies that the three pinned configurations have no added literal containing a space and no whitespace-stripping flag. Those exclusions are therefore vacuous on these snapshots. The implementation is restricted to these configurations.
- G0 requires the space and the next letter to be in the same arriving source ID. This is the immediate rule in the article. After full expansion no ID contains two bytes.
- G2 permits all 500 pairs in the common restart set. G0 and G2 use the same minimum-distance filter as Gigatoken. For d above one, their thinned variants model a batching policy. The selected sets at a larger distance need not be nested.

The original range selection operates on a complete byte buffer. To compare buffering under a common arrival schedule, we separately compute when the necessary evidence first becomes available. A candidate at zero-based byte offset k can be used after receiving k+1 bytes for G2 or k+2 bytes for the space test. Releases occur after whole-ID arrivals. An ID that contains only the opening space needs one additional ID of lookahead for the unrestricted space test. G0 would discard that candidate. We charge this wait to the space test while preserving the exact cut offset. Pending input is the cumulative bytes arrived minus the most recent released offset, recorded after each arrival and before the end signal. This projected pending suffix is neither the memory footprint of the Rust library nor a throughput estimate. Native arrivals and byte arrivals weight texts differently, so compare methods within each schedule.

For each distinct partition within one source stream both other tokenizers encode the fragments without special-token insertion. The concatenated integer vectors are compared directly to full conversion. Repeated policies or schedules with exactly matching fragment offsets share this evaluation. A separate full-source and byte-expanded decode check precedes sharing. Each CSV row counts a source stream once for cut and buffering metrics, and twice for the two directed vector comparisons. Results across settings reuse documents.

## Files

- strata.csv contains counts by source, input group, arrival schedule, distance and rule. The final two columns report vector discrepancies by destination. The delayed column counts selected cuts needing one more arrival after the space first arrived. The differs_from_space column counts streams whose selected offset sequence differs from Gigatoken at that distance. Early counts bytes before the final residual span.
- pending.csv contains histograms of pending bytes by source, schedule, distance and rule.
- summary.csv pools the three sources. Percentiles are nearest-rank quantiles across arrivals. The error denominator is directed_cases.

## Reproduction

From the root of the supplementary archive, the following offline command uses the Python standard library. It reconstructs all summaries, checks the native G0 and G2 histograms at minimum distance one against online/pending.csv and cross-checks grouped totals against online/streams.csv.

~~~sh
python gigatoken_comparison/check.py
~~~

With the pinned dependencies installed and the seven inputs already reconstructed, run the native experiment and compare all three CSV files.

~~~sh
python gigatoken_comparison/compare.py --assets inputs --workers 3 --check
~~~

Omitting --check in compare.py regenerates the CSV files. Use --workers 1 to reduce memory usage. Both scripts accept --data PATH for a separate copy of the supplementary archive containing extended_guard/ and online/. The scripts make no network requests. Keep Python assertions enabled.

An additional diagnostic independently reconstructs the unit-distance space rule. It starts with the archived G0 histogram, replaces only streams for which the raw-byte space test supplies extra cuts, verifies their target vectors, and independently counts byte-arrival suffixes. It also checks the resulting native histogram against pending.csv when present.

~~~sh
python gigatoken_comparison/crosscheck.py --assets inputs
~~~

## Main contrast at minimum distance one

| Schedule | Policy | Cuts | Early bytes (%) | P95 (bytes) | P99 (bytes) |
| --- | --- | ---: | ---: | ---: | ---: |
| Native IDs | Gigatoken | 2,593,797 | 97.22 | 298 | 1,208 |
| Native IDs | G0 | 2,593,713 | 97.22 | 298 | 1,208 |
| Native IDs | G2 | 4,187,727 | 99.33 | 43 | 120 |
| Single bytes | Gigatoken | 2,593,797 | 97.22 | 206 | 849 |
| Single bytes | G0 | 0 | 0 | 9,260 | 12,798 |
| Single bytes | G2 | 4,187,727 | 99.33 | 36 | 97 |

The unrestricted space rule finds 84 additional native cuts across 52 streams compared with G0. These cuts require waiting for a letter in the following ID. All 2,593,797 spaces remain detectable after expansion using one further arrival. The disappearance of G0 cuts under byte expansion is specific to the immediate same-ID control. A space-based splitter with lookahead retains its boundaries. The remaining difference in pending input reflects the wider set of transitions admitted by G2.
