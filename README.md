# Streaming conversion between byte-pair tokenizers

Code and derived records for *Preserving document rankings in streaming conversion between byte-pair tokenizers*.

A semicolon followed by a line feed is two tokens in the GPT-2 vocabulary used here and one token in the Qwen and Tulu vocabularies. Converting the two tokens separately can change a query's term counts. This repository tests where conversion can restart without changing the target sequence, and how source segmentation affects the choice of boundaries.

## Check the recorded results

Run from the repository root with Python 3.10 or later and assertions enabled. This step uses only the standard library and makes no network requests.

~~~sh
python replay.py
~~~

The checks read the committed records and recompute summary statistics. A successful run ends with `All requested checks passed.` To compare the five tables with a local copy of the paper, use `python replay.py --article /path/to/Manuscript.docx`. The manuscript is optional.

## Repeat the experiments

The experiments used Python 3.13.1. In a fresh Python 3.13 environment, install the [pinned packages](requirements.txt). The second command downloads nine public source files. The third repeats the native tokenizer calls and retrieval experiments.

~~~sh
python -m pip install -r requirements.txt
python rebuild.py --download --sources upstream --out inputs
python replay.py --assets inputs
~~~

`rebuild.py` checks seven compact JSON files against [assets_manifest.csv](assets_manifest.csv). It reuses files already present in `upstream/`. For offline reconstruction with local sources, copy the nine files listed in [SOURCES.md](SOURCES.md) into `upstream/` and omit `--download`. No language-model weights are needed.

The default replay runs one group at a time. Use `python replay.py --assets inputs --parallel 2` to run two groups concurrently. Some standalone scripts replace result files when called without `--check`. The replay commands above preserve them.

## Where to find a result

| Question | Records and code |
|---|---|
| Which byte pairs allow a restart? | [All 564 pairs](targets/cells.csv), [counterexamples](extended_guard/witnesses.csv), [boundary tests](extended_guard/guard.py) |
| Which cuts can a source vocabulary hide? | [Vocabulary comparison](targets/classes.csv), [interval scheduling](packing/) |
| How much input remains pending? | [Table 1 and Fig. 1](online/), [controls](probe/), [pre-final releases](prefinal/) |
| How do the input groups differ? | [Table 2 and Fig. 2](domain_study/paired.csv) |
| What changes when tokens are split into bytes? | [Fig. 3 predictions](perturbation/predictions.csv), [measurements](extended_guard/linear.csv) |
| Does the first result change relative to full conversion? | [Table 3, mixed gallery](retrieval/), [Table 4, overlap exclusions](finqa_holdout/) |
| Does a question retrieve its source page? | [Table 5, question-only retrieval](page_retrieval/) |

The benchmark has 5,414 inputs and six directed conversions per input. The mixed-gallery experiment measures ranking agreement on 1,038 queries across those six directions. The page-retrieval experiment reuses 1,024 FinQA questions and ranks 378 distinct pages. Its 6,144 comparisons measure source-page recovery.

## Recreate the figures

~~~sh
python figures.py figures
~~~

This writes three plots in EPS, PDF and PNG, plus four tables in `figures/Orange/`. The [reference tables](Orange/) include separate predictions and observations for Fig. 3. For the optional round trip through Orange, install Orange3 3.41.0 with Qt bindings and run `python figures.py figures --orange`.

Fig. 2 gives each document equal weight. Table 2 divides total released bytes by total input bytes. These summaries can differ even on the same inputs.

## Data access

The repository contains derived counts, ordered top-ten results, source mappings, digests and reconstruction scripts. The [source list](SOURCES.md) links to the original datasets, tokenizer files and code archives. Each source remains subject to its upstream terms.
