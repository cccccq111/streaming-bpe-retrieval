"""Independent unit-distance comparison from the archived G0 histogram.

Recompute changed native streams and all byte-arrival histograms. This script
also works before the longer distance sweep, using only the reference suite
and the seven reconstructed assets. No output files are written.
"""

import argparse
import re
import sys
from collections import Counter
from itertools import accumulate
from pathlib import Path

import numpy as np
from check import percentile, rows

HERE = Path(__file__).resolve().parent


def check(root, assets):
    sys.path.insert(0, str(root / "extended_guard"))
    import guard as g

    native = {
        (r["source"], r["group"], int(r["index"])): r for r in rows(root / "online/streams.csv")
    }
    hist = Counter(
        {
            int(r["bytes"]): int(r["arrivals"])
            for r in rows(root / "online/pending.csv")
            if r["rule"] == "G0"
        }
    )
    tokens = {s: g.tokenizer(assets, s) for s in g.NAMES}
    tables = {s: g.byte_table(t) for s, t in tokens.items()}
    traits = {s: g.classify(t) for s, t in tables.items()}
    count = Counter()
    pb = np.zeros(20000, dtype=np.int64)
    pg = np.zeros_like(pb)
    for group, index, text, _ in g.samples(assets):
        for raw, srcs in [
            (text.encode(), ("gpt", "tulu")),
            (tokens["qwen"].normalizer.normalize_str(text).encode(), ("qwen",)),
        ]:
            spaces = [
                j
                for j in range(1, len(raw) - 1)
                if raw[j] == 32 and raw[j - 1 : j].isalnum() and raw[j + 1 : j + 2].isalpha()
            ]
            common = [
                m.start() for m in re.finditer(rb"(?<=[!-~])[ \t\v\f]|(?<=[a-zA-Z0-9])[\r\n]", raw)
            ]
            for s in srcs:
                r = native[s, group, index]
                assert len(raw) == int(r["bytes"])
                assert len(common) == int(r["cuts_G2"])
                assert len(spaces) >= int(r["cuts_G0"])
                count.update(
                    cuts=len(spaces),
                    early=spaces[-1] if spaces else 0,
                    delayed=len(spaces) - int(r["cuts_G0"]),
                )
                if len(spaces) == int(r["cuts_G0"]):
                    continue
                count.update(changed=1)
                ids = tokens[s].encode(text, add_special_tokens=False).ids
                parts = [tables[s][i] for i in ids]
                assert b"".join(parts) == raw
                ends = list(accumulate(map(len, parts)))
                g0 = [k for j, k in g.find_cuts(ids, traits[s])[0]]
                assert set(g0) <= set(spaces) <= set(ends)
                for sign, offsets in [(-1, g0), (1, spaces)]:
                    released = 0
                    queue = iter(offsets)
                    current = next(queue, None)
                    for end in ends:
                        if current is not None and current + 2 <= end:
                            released = current
                            current = next(queue, None)
                        hist[end - released] += sign
                for t, target in tokens.items():
                    if t == s:
                        continue
                    enc = lambda b: target.encode(b.decode(), add_special_tokens=False).ids
                    assert enc(raw) == [
                        k for a, b in zip([0] + spaces, spaces + [len(raw)]) for k in enc(raw[a:b])
                    ]
            z = np.arange(1, len(raw) + 1, dtype=np.int64)
            for data, points, delay in [(pb, spaces, 1), (pg, common, 0)]:
                a = np.zeros_like(z)
                if points:
                    a[np.asarray(points) + delay] = points
                freq = np.bincount(z - np.maximum.accumulate(a))
                data[: len(freq)] += len(srcs) * freq
    assert sum(hist.values()) == 8763946 and min(hist.values()) >= 0
    print(count)
    print("Native Gigatoken P50 P95 P99", [percentile(hist, 8763946, p) for p in [50, 95, 99]])
    for a in (pb, pg):
        print(
            "Byte arrivals P50 P95 P99",
            a.sum(),
            a.cumsum().searchsorted(a.sum() * np.array([0.5, 0.95, 0.99])),
        )
    if (HERE / "pending.csv").is_file():
        other = Counter()
        for r in rows(HERE / "pending.csv"):
            if (
                r["segmentation"] == "native"
                and r["minimum_bytes"] == "1"
                and r["method"] == "Gigatoken"
            ):
                other[int(r["bytes"])] += int(r["frequency"])
        assert other == +hist
        print("Native histogram matches the full sweep.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=HERE.parent)
    ap.add_argument("--assets", type=Path, required=True)
    args = ap.parse_args()
    check(args.data.resolve(), args.assets.resolve())
