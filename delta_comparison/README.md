# Character transitions and irrevocable restarts

This comparison independently implements the transition predicate in
[Zhang and Cao, *Delta Tokenizer*, arXiv:2610.19801v1, Appendix S4](https://arxiv.org/html/2610.19801v1#A4).
It compares possible cut positions and resulting token IDs. The published
system also checks its supported configurations, special strings and
normalization, and places a bounded number of cuts for parallel execution.
Here we take every eligible cut. We did not run that system, its session
repair logic or its scheduler. No runtime, latency or system-level performance
comparison follows from these measurements.

## Reproduction

Run at the root of the extracted supplement or repository, with assertions
enabled. The first two commands use the Python standard library. The second
also checks native G2 counts against the archived stream and stratum records.
The third uses the seven reconstructed inputs and tokenizers 0.22.2.

```sh
python delta_comparison/check.py
python delta_comparison/check.py --data .
python delta_comparison/delta.py --assets inputs --check
```

For a relocated copy, supply the repository root with `--data PATH` to
either program. The native replay uses up to three workers, one per source.
Pass `--workers 1` if needed. Omitting `--check` on `delta.py` regenerates
all four CSVs in this directory. The offline checker only reads files.

## Matched comparisons

The alphabet contains the 94 printable nonspace ASCII characters and the
six ASCII whitespace characters. We write L for letters, N for digits,
W for whitespace and O for punctuation and symbols. The S4 candidate
transitions are LN, LO, LW, NL, NO, NW, ON and OW. Exclude LO before
the straight apostrophe and OW before CR or LF. There are 3,792 accepted
ordered pairs among the 10,000 tested. These classes are unambiguous on
the selected alphabet. Non-ASCII bytes never count as O.

**Matched domain.** S4-W restricts that predicate to the 564 transitions
from graphic ASCII to ASCII whitespace. G2 is computed independently by
the article's boundary scanner. They agree on all 564 decisions and accept
exactly 500. The other 64 all fail the supplied complete-vector tests for
Qwen and Tulu. They are valid for GPT-2, although 60 can be internal to
a Qwen or Tulu source ID, leaving 504 invariant GPT-2 pairs. These counts
use the source inventories and the article's proofs. A successful finite
test alone cannot demonstrate validity for every continuation.

We examine the full corpus for S4-W, including texts with non-ASCII
characters. A scan of concatenated spellings finds every candidate raw
offset. Intersecting those offsets with native ID boundaries gives the
visible subset. The native source decoder must return the same text on
the original IDs and their complete expansion into one-byte IDs. We
compare S4-W offsets individually with G2, including the number of source
IDs before each cut. We encode the shared partition once per direction
and compare its entire concatenated target vector, including the last
fragment, with a fresh whole-text encoding. This tests a restricted
character predicate on the three study profiles, without assuming any of
the profiles passes Delta Tokenizer's configuration admission checks.

**Wider offline domain.** S4-A retains all eight transition types on the
selected alphabet. We restrict both arms to complete documents consisting
entirely of these 100 ASCII characters and containing no occurrence of
any added literal from any of the three inventories. The selection uses
original text before source tokenization. We verify unchanged source text
and unchanged target normalization. For these documents every substring
is NFC-stable and there is no special string to cross. No extrapolation to
other normalization contexts is needed. S4-A counts cuts in complete text,
then compares the partition restricted to visible source boundaries.
Identical partitions share one encoding. Every distinct partition is
checked with the same target tokenizer as the whole-document reference.
The unrestricted S4-A transition grid extends beyond the domain of the
article's maximality theorem.

All byte totals count a source stream once for each of its two destinations.
The field `early_bytes` sums the final visible cut offset of each document
(zero for no cut). The field `singleton_bytes` counts bytes in spans
ending at visible cuts and containing exactly one source ID. The
denominator is total decoded source bytes. On complete-text S4-A these
describe the resulting partition only. They do not establish an online
release guarantee, a cache hit rate or a measured delay.

| Documents | Partition | Directed cases | Visible cuts | Final cut coverage | Singleton coverage | ID mismatches |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All 5,414 | S4-W and G2 | 32,484 | 8,375,454 | 99.33% | 52.12% | 0 |
| Same 4,352 ASCII documents | S4-W and G2 | 26,112 | 7,573,248 | 99.46% | 53.63% | 0 |
| Same 4,352 ASCII documents | S4-A | 26,112 | 9,958,074 | 99.78% | 64.89% | 0 |

No candidate cut in these rows was hidden inside a native ID. The wider
offline predicate added 2,384,826 cuts and 6,179,558 singleton bytes on
54,902,760 source bytes. Thus it admits more cuts than the common
whitespace predicate on these complete inputs.

## What changes when the suffix is unknown?

For each added entry in each target, take its spelling as single-byte
source IDs. At every internal S4-A cut with a nonempty suffix still unseen,
let x be the left prefix, y the first byte on the right, and z the rest.
Keep cases where xy contains no complete added string. All retained
prefixes satisfy the split equality on xy. Completing xyz produces one
added ID, while the same split gives a different vector in all 1,306
probes across 279 target-specific added entries. Of the probes, 1,292
use entries flagged special and 14 use Qwen's other added entries.

For example, with Qwen, x is `<|endoftext`, y is `|` and z is `>`.
The LO cut works on xy. Completing the literal gives ID 151643,
which a committed encoding of x cannot reproduce. The complete-text
special-string check in S4 would exclude this cut. These are counterexamples
to committing an apparent boundary before its context is known. They are
not failures of the published complete-input method. An ASCII whitespace
character cannot complete or continue any of the added literals here.

## Records

- `pairs.csv` gives all 10,000 pair decisions. Target validity, inventory
  positions and a direct native split test are supplied only within the
  564-pair domain. CR uses the suffix CR LF TAB CR LF and LF uses LF SPACE LF.
- `documents.csv` gives original row keys, source lengths, raw and visible
  cut counts, partition sizes and vector mismatches. Wider fields are blank
  outside the selected subset. The row index for code, command pages and
  generated strings refers to the single mixed-panel manifest.
- `summary.csv` aggregates the same rows by domain and direction, with
  `all` for pooled entries. The `ascii` panel compares S4-W and S4-A on
  identical records. It reuses a subset of the `all` panel.
- `prefixes.csv` records each added ID and hexadecimal spelling, cut
  offset in bytes and all four native vectors for the continuation probe.
