# Source code, multilingual documentation, and synthetic stress suite

This module deterministically builds 1,318 benchmark records indexed zero-based in `panel.json`, combining real-world source code, multilingual technical documentation, and adversarial stress patterns. `manifest.csv` records every item's group, upstream project, path or generator key, UTF-8 byte length, and SHA-256 digest without redistributing third-party archives.

| Files | Upstream release | Selection criteria |
|---|---|---|
| 384 | [CPython v3.12.5](https://github.com/python/cpython/tree/v3.12.5), `ff3bc82f7c9882c27aad597aac79355da7257186` | `Lib/` `.py` files, 1,024–16,384 bytes |
| 384 | [Go go1.23.0](https://github.com/golang/go/tree/go1.23.0), `6885bad7dd86880be6929c02085e5c7a67ff2887` | `src/` `.go` files, 1,024–16,384 bytes |
| 320 | [tldr-pages v2.3](https://github.com/tldr-pages/tldr/tree/v2.3), `3b17800dbd75c5e19287e2f955c5886c446d2ec3` | Common command pages, 128–8,192 bytes (40 per language) |

The multilingual split covers Chinese, Hindi, Russian, Korean, Japanese, French, Spanish, and Tamil in fixed order. Within each project or language, eligible paths (excluding `vendor/`, `testdata/`, null bytes, invalid UTF-8, and duplicate contents) are ordered deterministically by the SHA-256 digest of `pair-study-v1/PROJECT/PATH`, keeping exact raw file bytes.

The final 230 records are generated deterministically by `build_panel.py`, evaluating ten adversarial string families (whitespace-free runs, separator runs, punctuation–line-ending clusters, combining-mark chains, mixed scripts, horizontal separators, word runs, numeric lines, emoji sequences, and mixed punctuation) across 23 scale levels.

Run `python panel/build_panel.py --download --out inputs` (or `--source-dir FOLDER` with local `cpython.zip`, `go.zip`, and `tldr2.zip`) to verify every file digest and reproduce `panel.json` byte-for-byte. Upstream repositories remain subject to their respective open licenses ([CPython](https://github.com/python/cpython/blob/v3.12.5/LICENSE), [Go](https://github.com/golang/go/blob/go1.23.0/LICENSE), and [tldr-pages](https://github.com/tldr-pages/tldr/tree/v2.3)).
