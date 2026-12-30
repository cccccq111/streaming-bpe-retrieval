# Standalone public replay on GSM8K and the three tokenizers

This module provides a lightweight, fully offline verification path covering the three pinned tokenizers and the 1,024-document GSM8K benchmark using Python 3.10+ and `tokenizers==0.22.2`. Keep this directory alongside `extended_guard/` and `retrieval/`, place the four public upstream files below at the listed paths, and run the script (no network requests are made):

| Local path | Public upstream source |
|---|---|
| `upstream/gpt.json` | [GPT-2 tokenizer](https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json) |
| `upstream/qwen.json` | [Qwen2.5-3B-Instruct tokenizer](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/resolve/aa8e72537993ba99e69dfaafa59ed015b17504d1/tokenizer.json) |
| `upstream/tulu.json` | [Llama-3.1-Tulu-3-8B tokenizer](https://huggingface.co/allenai/Llama-3.1-Tulu-3-8B/resolve/666943798adbde0b1aff34626007e26986a3c107/tokenizer.json) |
| `upstream/test.jsonl` | [GSM8K test split](https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl) |

Run all stages from the repository root:

~~~sh
python public_replay/public.py --tokens upstream --test upstream/test.jsonl
~~~

The script checks the compact JSON representations of the three tokenizers. It normalizes the line endings in the GSM8K source before checking its digest and selects the 1,024 rows in [the mapping](../retrieval/gsm8k_map.csv). The default run also checks the vocabulary inventories, boundary cases and 6,144 directed GSM8K conversions per rule.

To keep the four compact JSON files and stop after preparation, run the following command.

~~~sh
python public_replay/public.py --tokens upstream --test upstream/test.jsonl --only prepare --out inputs
~~~

Individual verification stages can also be executed directly (the first two require only the three tokenizer snapshots):

~~~sh
python public_replay/public.py --tokens upstream --only inventory
python public_replay/public.py --tokens upstream --only edges
python public_replay/public.py --tokens upstream --test upstream/test.jsonl --only gsm8k
~~~
