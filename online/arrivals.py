"""Online conversion with an unrestricted graphic/whitespace control and an exact restart.
The native target is called only on the pending raw span. All natural inputs are valid UTF-8.
"""

from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv, io, sys, argparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "extended_guard"))
import guard as g

RULES = ["G0", "G1", "G2", "All564"]


def save(filename, columns, rows, check):
    dest = HERE / filename
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(columns)
    w.writerows(rows)
    if check:
        g.require(dest.read_text("utf8") == buf.getvalue(), "Difference in " + dest.name)
    else:
        dest.write_bytes(buf.getvalue().encode())


def records(arg):
    src, assets = arg
    source = g.tokenizer(assets, src)
    tbl = g.byte_table(source)
    dst = {name: g.tokenizer(assets, name) for name in g.NAMES if name != src}
    enc = {name: g.cached_target(t) for name, t in dst.items()}
    freq = [Counter() for _ in RULES]
    stats = defaultdict(Counter)
    streams = []
    for group, row, text, _ in g.samples(assets):
        ids = source.encode(text, add_special_tokens=False).ids
        a = [0] * 4
        pending = [0] * 4
        peaks = [0] * 4
        positions = [0] * 4
        counts = [0] * 4
        buffers = {k: bytearray() for k in (2, 3)}
        emitted = {(k, t): [] for k in buffers for t in dst}
        last = -1
        end = 0
        single_count = single_bytes = 0
        for j, tok in enumerate(ids):
            part = tbl[tok]
            initial = part[0]
            alnum = 65 <= last <= 90 or 97 <= last <= 122 or 48 <= last <= 57
            broad = 33 <= last <= 126 and initial in (9, 10, 11, 12, 13, 32)
            common = broad and (initial not in (10, 13) or alnum)
            base = initial == 32 and alnum
            cut = [base and part[1:2].isalpha(), base, common, broad]
            for k in range(4):
                if cut[k]:
                    if k == 3 and positions[k] + 1 == j:
                        single_count += 1
                        single_bytes += pending[k]
                    counts[k] += 1
                    positions[k] = j
                    a[k] = end
                    pending[k] = 0
                pending[k] += len(part)
                if pending[k] > peaks[k]:
                    peaks[k] = pending[k]
                freq[k][pending[k]] += 1
            if not (pending[0] >= pending[1] >= pending[2] >= pending[3] > 0):
                raise ValueError("Suffix order")
            for k, buf in buffers.items():
                if cut[k]:
                    val = bytes(buf)
                    for t in dst:
                        emitted[k, t].extend(enc[t](val))
                    buf.clear()
                buf.extend(part)
                if len(buf) != pending[k]:
                    raise ValueError("Suffix mismatch")
            end += len(part)
            last = part[-1]
        streams.append([src, group, row, len(ids), end, *peaks, *a, *counts])
        decoded = source.decode(ids, skip_special_tokens=False)
        for t, target in dst.items():
            gold = target.encode(decoded, add_special_tokens=False).ids
            for k, buf in buffers.items():
                emitted[k, t].extend(enc[t](bytes(buf)))
            err = int(emitted[3, t] != gold)
            g.require(
                emitted[2, t] == gold and (not err or (counts[3] > counts[2] and t != "gpt")),
                "Vector disagreement outside exception cells",
            )
            stats[t, group].update(
                cases=1,
                active=int(counts[3] > 0),
                bytes=end,
                cuts=counts[3],
                early=a[3],
                singleton_count=single_count,
                singleton_bytes=single_bytes,
                extra_cuts=counts[3] - counts[2],
                exposed=int(counts[3] > counts[2]),
                errors=err,
            )
    print(src, "completed", len(streams), "streams", flush=True)
    return src, streams, freq, dict(stats)


def summarize(f):
    count = sum(f.values())
    cutoffs = [(count * p + 99) // 100 for p in (50, 90, 95, 99)]
    cumul = 0
    qs = []
    for key, n in sorted(f.items()):
        cumul += n
        while len(qs) < 4 and cumul >= cutoffs[len(qs)]:
            qs.append(key)
    return [count, sum(v * k for k, v in f.items()), *qs, max(f)]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    g.require(g.tokenizers.__version__ == "0.22.2", "Tokenizer version")
    metrics = "cases active bytes cuts early singleton_count singleton_bytes extra_cuts exposed errors".split()
    all_freq = [Counter() for _ in RULES]
    rows = []
    strata = []
    total = Counter()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for src, streams, freq, stats in ex.map(records, [(key, a.assets) for key in g.NAMES]):
            rows += streams
            for hist, f in zip(all_freq, freq):
                hist.update(f)
            for (t, domain), z in stats.items():
                strata.append([src, t, domain, *[z[m] for m in metrics]])
                total.update(z)
    save(
        "streams.csv",
        ["source", "group", "index", "ids", "bytes"]
        + [prefix + "_" + key for prefix in ("peak", "early", "cuts") for key in RULES],
        rows,
        a.check,
    )
    save("all_pairs.csv", ["source", "target", "group", *metrics], strata, a.check)
    save(
        "pending.csv",
        ["rule", "bytes", "arrivals"],
        ([key, n, v] for key, h in zip(RULES, all_freq) for n, v in sorted(h.items())),
        a.check,
    )
    values = [[key, *summarize(h)] for key, h in zip(RULES, all_freq)]
    save(
        "arrival_summary.csv",
        "rule arrivals sum_bytes p50 p90 p95 p99 max".split(),
        values,
        a.check,
    )
    print(total, values)
