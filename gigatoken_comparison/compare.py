"""Independent space-boundary experiment. See README.md for provenance and scope."""

import argparse
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import accumulate
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPACES = re.compile(rb"(?<=[0-9a-zA-Z]) (?=[a-zA-Z])")
LIMITS = (1, 64, 256, 1024, 10000)
RULES = ("Gigatoken", "G0", "G2")
METRICS = "streams arrivals bytes cuts active early delayed peak_sum differs_from_space errors_target1 errors_target2".split()


def select(points, width):
    # Greedy thinning of an ordered list of interior offsets. The last
    # fragment can be shorter than width. The empty input has no cuts.
    next_ok = max(1, width)
    kept = []
    for offset in points:
        if offset >= next_ok:
            kept.append(offset)
            next_ok = offset + max(1, width)
    return tuple(kept)


def worker(args):
    source, root, assets = args
    sys.path.insert(0, str(root / "extended_guard"))
    import guard as g
    import numpy as np

    assert g.tokenizers.__version__ == "0.22.2"
    src = g.tokenizer(assets, source)
    table = g.byte_table(src)
    traits = g.classify(table)
    singles = {s[0]: i for i, s in enumerate(table) if len(s) == 1}
    assert len(singles) == 256
    targets = [t for t in g.NAMES if t != source]
    tok = [g.tokenizer(assets, t) for t in targets]
    encode = [g.cached_target(t) for t in tok]
    # g.tokenizer checks that no added literal contains a space or strips
    # whitespace, exhausting the two added-token exclusions on this panel.
    counts = defaultdict(Counter)
    hist = defaultdict(lambda: np.zeros(20000, dtype=np.int64))
    for sample, (group, row, text, _) in enumerate(g.samples(assets)):
        ids = src.encode(text, add_special_tokens=False).ids
        parts = [table[i] for i in ids]
        raw = b"".join(parts)
        decoded = src.decode(ids, skip_special_tokens=False)
        assert raw == decoded.encode() and raw
        assert src.decode([singles[b] for b in raw], skip_special_tokens=False) == decoded
        gold = [t.encode(decoded, add_special_tokens=False).ids for t in tok]
        native0, _, native2 = g.find_cuts(ids, traits)
        spaces = tuple(m.start() for m in SPACES.finditer(raw))
        immediate = tuple(k for j, k in native0)
        common = tuple(k for j, k in native2)
        assert set(immediate) <= set(spaces) <= set(common)
        # Check all-positions G2 for byte arrivals independently of native IDs.
        broad = tuple(
            m.start() for m in re.finditer(rb"(?<=[!-~])[ \t\v\f]|(?<=[a-zA-Z0-9])[\r\n]", raw)
        )
        assert broad == common
        endpoints = np.array(list(accumulate(map(len, parts))), dtype=np.int64)
        endpoints2 = np.arange(1, len(raw) + 1, dtype=np.int64)
        assert not set(spaces).difference(endpoints.tolist())
        memo = {}

        def errors(cuts):
            if cuts not in memo:
                out = [[], []]
                left = 0
                for right in (*cuts, len(raw)):
                    blob = raw[left:right]
                    out[0].extend(encode[0](blob))
                    out[1].extend(encode[1](blob))
                    left = right
                memo[cuts] = (int(out[0] != gold[0]), int(out[1] != gold[1]))
            return memo[cuts]

        for seg, ends in (("native", endpoints), ("bytes", endpoints2)):
            # A space followed by a letter may need one additional arrival.
            # In byte streams G0 cannot observe two bytes in the same ID.
            arrival_stats = {}
            for width in LIMITS:
                space = select(spaces, width)
                for alg, cuts in zip(
                    RULES,
                    (
                        space,
                        select(immediate, width) if seg == "native" else (),
                        select(common, width),
                    ),
                ):
                    err1, err2 = errors(cuts)
                    delayed = alg == "Gigatoken"
                    sig = (cuts, delayed)
                    if sig not in arrival_stats:
                        pos = np.asarray(cuts, dtype=np.int64)
                        # Offset k means that byte k (zero-based) starts
                        # the right span. Evidence ends at k+1 or k+2.
                        first = ends.searchsorted(pos + 1)
                        when = ends.searchsorted(pos + 1 + int(delayed))
                        assert np.all(when - first <= 1) and np.all(when < len(ends))
                        assert np.all(ends[first - 1] == pos)
                        assert np.all(when[1:] > when[:-1])
                        released = np.zeros_like(ends)
                        released[when] = pos
                        np.maximum.accumulate(released, out=released)
                        pending = ends - released
                        assert pending.min() > 0
                        bucket = np.bincount(pending)
                        arrival_stats[sig] = (int((when - first).sum()), len(bucket) - 1, bucket)
                    wait, peak, bucket = arrival_stats[sig]
                    key = (source, seg, width, alg)
                    hist[key][: len(bucket)] += bucket
                    vals = (
                        1,
                        len(ends),
                        len(raw),
                        len(cuts),
                        int(bool(cuts)),
                        cuts[-1] if cuts else 0,
                        wait,
                        peak,
                        int(cuts != space),
                        err1,
                        err2,
                    )
                    counts[(*key, group, *targets)].update(dict(zip(METRICS, vals)))
        if sample % 1200 == 1199:
            print(source, sample + 1, flush=True)
    print(source, "done", flush=True)
    return dict(counts), dict(hist)


def main():
    from check import emit, summarize, validate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument(
        "--data", type=Path, default=HERE.parent, help="Root of the reproduction suite"
    )
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    tasks = [(s, a.data.resolve(), a.assets.resolve()) for s in ("gpt", "qwen", "tulu")]
    records = {}
    hist = {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for stats, counts in pool.map(worker, tasks):
            records.update(stats)
            hist.update(counts)
    data = [[*key, *[stats[k] for k in METRICS]] for key, stats in sorted(records.items())]
    freq = [
        [*key, i, int(cnt)] for key, h in sorted(hist.items()) for i, cnt in enumerate(h) if cnt
    ]
    emit(
        "strata",
        "source segmentation minimum_bytes method group target1 target2".split() + METRICS,
        data,
        a.check,
    )
    emit(
        "pending", "source segmentation minimum_bytes method bytes frequency".split(), freq, a.check
    )
    summarize(a.check)
    validate(a.data.resolve())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
