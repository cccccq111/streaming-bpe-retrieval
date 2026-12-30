# Exact optimization of visible marks in fixed words

This directory implements and verifies Proposition 3 and Theorem 4 across all three tokenizer vocabularies and all 5,414 benchmark documents. Run offline verification from the repository root with `python packing/check_records.py`, or recompute every inventory check, dynamic program, and witness table from the rebuilt inputs with:

~~~sh
python -B packing/packing.py --assets inputs --check
~~~

The script uses `tokenizers==0.22.2` and imports helper utilities from `extended_guard/guard.py` (pass `--guard-dir PATH` if relocating directories). Omitting `--check` regenerates all four CSV tables.

## Combinatorial verification

1. **Exhaustive two-run inventory check.** Scanning all 330,179 distinct source IDs (including added tokens) confirms that GPT-2 has zero internal occurrences of pairs in $U$, while every one of the 1,915 Qwen and 1,928 Tulu entries containing a pair in $U$ contains exactly one such pair (always in $P \times L$) and has the exact two-run structure of Theorem 4 (a nonempty non-CR/LF prefix followed by a nonempty CR/LF suffix).
2. **Dual-algorithm interval scheduling.** On every native Qwen and Tulu stream (using each source's exact decoded raw byte sequence), we collect all matching dictionary intervals covering marks in $P \times L$ and solve the weighted interval scheduling problem with two independent implementations: the $O(n+m)$ endpoint-bucket dynamic program from Online Resource 1 (using mark prefix sums) and a sort-and-binary-search solver. Both implementations agree identically on every document and match the direct count of individually hideable marks predicted by Theorem 4.
3. **Power-set and conflict validation.** Because the two-run property guarantees pairwise disjointness of witnesses for distinct marks, every subset of the $h$ individually hideable marks is simultaneously hideable. The script verifies full-set witness disjointness on every document, exhaustively enumerates all valid factorizations on five test strings per inventory to confirm exact $2^h$ power-set generation, and tests synthetic conflicting dictionaries where Theorem 4's two-run condition is deliberately violated.

## Output files and headline findings

- `inventory.csv` summarizes full-vocabulary two-run verification counts and exhaustive small-string enumeration totals (`small_masks`).
- `summary.csv` aggregates total marks, matching interval counts, conflict counts (zero across all 5,414 documents), and native excess visibility by source and domain.
- `pairs.csv` profiles all 64 pairs in $P \times L$ per source, recording the sole crossing vocabulary ID (`sole_id`, `sole_hex`) wherever unique.
- `native_visible.csv` lists all 113 native visible occurrences per source (zero-based row and byte offsets), supplying a concrete covering witness for each of the 112 hideable positions and leaving witness fields blank for the single forced position.

Across all 5,414 documents, Qwen and Tulu each encounter 124,041 occurrences of $P \times L$ (spanning 31 punctuation–LF pairs plus `#` + CR). Native segmentation exposes 113 occurrences across 60 documents, yet our algorithm proves that 124,040 of the 124,041 marks can be hidden simultaneously—pinpointing the exact single unavoidable mark at panel row 669, byte offset 952 (`^` + LF preceded by `&`, where the sole spanning entry requires a leading space: `20 5E 0A`).
