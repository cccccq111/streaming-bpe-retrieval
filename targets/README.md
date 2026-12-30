# Target validity versus source segmentation invariance

This directory verifies Theorem 2 and the sharp separation of target restart validity from source vocabulary visibility (564 vs. 504 vs. 500 pairs), together with the irrevocable-prefix counterexamples and GPT-2 target comparison. Run from the repository root with Python 3.10+ and `tokenizers==0.22.2` (omit `--check` to regenerate the five CSV tables; pass `--package PATH` if running a standalone copy):

~~~sh
python targets/target.py --assets inputs --check
~~~

## Separating target safety from source visibility

Across the 564 graphic–whitespace ASCII pairs $U$, GPT-2 permits restarts on all 564 pairs while Qwen and Tulu each permit restarts on exactly 500 pairs ($R$). Letting $C \subseteq U$ denote the intersection of valid restart sets for the chosen targets and $I \subseteq U$ the set of pairs occurring internally inside any chosen source vocabulary, Theorem 2 proves that the unique largest valid restart set invariant under all source segmentations is $V = C \setminus I$.

Scanning all three vocabularies reveals that GPT-2 has zero internal pairs in $U$, whereas Qwen and Tulu contain 1,915 and 1,928 internal occurrences spanning the exact same 60 pairs in $P \times L$ (leaving four absent pairs: `<`, `@`, `^`, and `~` followed by CR). Consequently:
- For a GPT-2 target across all three sources, target validity admits **564** pairs while segmentation invariance admits **504** pairs.
- Across all three targets and sources, $R$ is disjoint from $I$, so all **500** common pairs are simultaneously valid and segmentation-invariant.

## Files and verified findings

- `classes.csv` records exact $|I|$ and $|V|$ counts for 16 settings (one source or all sources, crossed with one target or the common rule) (reproducing the table in Online Resource 1, Section 5).
- `cells.csv` profiles all 564 candidate pairs, including internal occurrence counts, concrete intact vocabulary IDs with hexadecimal spellings, and native visible vs. hidden corpus counts.
- `prefix.csv` verifies the two irrevocable-prefix counterexamples (including Tulu IDs `[31, 50718]` into Qwen) over the empty continuation and all 256 single-byte continuations, illustrating why prefix stability does not imply restartability.
- `occurrences.csv` and `coverage.csv` compare the 500-, 504-, and 564-pair rules into GPT-2 on all 5,414 documents (10,828 Qwen/Tulu-to-GPT-2 comparisons per condition). Across each source, 123,928 of 124,041 pairs outside G2 are concealed natively while only 113 are visible, and none of the four extra 504-rule pairs occur in the corpus. Full byte expansion exposes all 124,041 positions while remaining 100% exact into GPT-2 (releasing 35,073 and 35,070 additional early bytes for Qwen and Tulu, respectively).
