"""Reaggregate Gigatoken comparisons and cross-check existing measurements. Standard library only."""

import argparse
import csv
import io
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def emit(name, headers, records, check):
    dst = HERE / (name + ".csv")
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(headers)
    w.writerows(records)
    if check:
        assert dst.read_text(encoding="utf8") == buf.getvalue(), name
    else:
        dst.write_bytes(buf.getvalue().encode())
    print("Verified" if check else "Created", dst.name, len(records), flush=True)


def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def percentile(hist, counts, p):
    threshold = (counts * p + 99) // 100
    for k, v in sorted(hist.items()):
        threshold -= v
        if threshold <= 0:
            return k
    raise AssertionError("Missing observations")


def summarize(check=True):
    counters = defaultdict(Counter)
    frequencies = defaultdict(Counter)
    for record in rows(HERE / "strata.csv"):
        key = record["segmentation"], int(record["minimum_bytes"]), record["method"]
        counters[key].update({k: int(v) for k, v in list(record.items())[7:]})
    for record in rows(HERE / "pending.csv"):
        key = record["segmentation"], int(record["minimum_bytes"]), record["method"]
        frequencies[key][int(record["bytes"])] += int(record["frequency"])
    assert counters.keys() == frequencies.keys() and len(counters) == 30
    data = []
    for key, c in sorted(counters.items()):
        h = frequencies[key]
        count = sum(h.values())
        assert count == c["arrivals"] and min(h) > 0
        assert c["streams"] == 16242 and c["bytes"] == 30863103
        assert count == (8763946 if key[0] == "native" else c["bytes"])
        qs = [percentile(h, count, p) for p in (50, 95, 99)]
        pct = lambda a, b: f"{100 * a / b:.6f}"
        vals = [
            c[k]
            for k in (
                "streams",
                "arrivals",
                "bytes",
                "cuts",
                "active",
                "early",
                "delayed",
                "differs_from_space",
            )
        ]
        data.append(
            [
                *key,
                *vals,
                *qs,
                max(h),
                pct(c["early"], c["bytes"]),
                2 * c["streams"],
                c["errors_target1"] + c["errors_target2"],
            ]
        )
    headers = (
        "segmentation minimum_bytes method streams arrivals bytes cuts active early delayed "
        "differs_from_space p50 p95 p99 max early_pct directed_cases errors"
    ).split()
    emit("summary", headers, data, check)


def validate(root):
    # Match G0/G2 against the independently generated native records.
    orig = defaultdict(Counter)
    for v in rows(root / "online/streams.csv"):
        for arm in ("G0", "G2"):
            orig[v["source"], v["group"], arm].update(
                streams=1,
                arrivals=int(v["ids"]),
                bytes=int(v["bytes"]),
                cuts=int(v["cuts_" + arm]),
                active=int(int(v["cuts_" + arm]) > 0),
                early=int(v["early_" + arm]),
                peak_sum=int(v["peak_" + arm]),
            )
    keys = {}
    for v in rows(HERE / "strata.csv"):
        src, grp, seg, arm = (v[k] for k in ("source", "group", "segmentation", "method"))
        width = int(v["minimum_bytes"])
        key = (src, grp, seg, width, arm)
        assert key not in keys
        assert sorted([src, v["target1"], v["target2"]]) == ["gpt", "qwen", "tulu"]
        m = keys[key] = Counter({k: int(x) for k, x in list(v.items())[7:]})
        assert m["errors_target1"] == m["errors_target2"] == 0
        assert 0 <= m["delayed"] <= m["cuts"] and m["early"] < m["bytes"]
        if arm != "Gigatoken":
            assert m["delayed"] == 0
        if arm == "Gigatoken":
            assert m["differs_from_space"] == 0
            if seg == "bytes":
                assert m["delayed"] == m["cuts"]
        if seg == "bytes" and arm == "G0":
            assert m["cuts"] == m["early"] == 0
        if width == 1 and arm != "Gigatoken" and seg == "native":
            assert all(m[k] == x for k, x in orig[src, grp, arm].items())
    assert len(keys) == 540
    for (src, grp, seg, width, arm), m in keys.items():
        if seg == "bytes" and arm != "G0":
            ref = keys[src, grp, "native", width, arm]
            assert all(m[k] == ref[k] for k in ("cuts", "active", "early", "streams", "bytes"))
        if arm == "Gigatoken":
            assert m["cuts"] <= keys[src, grp, seg, width, "G2"]["cuts"]
            assert m["cuts"] >= keys[src, grp, seg, width, "G0"]["cuts"]
    orig_hist = Counter()
    new_hist = Counter()
    for r in rows(root / "online/pending.csv"):
        if r["rule"] in ("G0", "G2"):
            orig_hist[r["rule"], int(r["bytes"])] += int(r["arrivals"])
    for r in rows(HERE / "pending.csv"):
        if (
            r["method"] in ("G0", "G2")
            and r["minimum_bytes"] == "1"
            and r["segmentation"] == "native"
        ):
            new_hist[r["method"], int(r["bytes"])] += int(r["frequency"])
    assert orig_hist == new_hist
    expected = {
        ("native", "Gigatoken"): (2593797, 30004052, 84, 0, 14, 298, 1208),
        ("native", "G0"): (2593713, 30004052, 0, 52, 14, 298, 1208),
        ("native", "G2"): (4187727, 30657248, 0, None, 6, 43, 120),
        ("bytes", "Gigatoken"): (2593797, 30004052, 2593797, 0, 9, 206, 849),
        ("bytes", "G0"): (0, 0, 0, None, 1916, 9260, 12798),
        ("bytes", "G2"): (4187727, 30657248, 0, None, 5, 36, 97),
    }
    for r in rows(HERE / "summary.csv"):
        if int(r["minimum_bytes"]) == 1:
            gold = expected.pop((r["segmentation"], r["method"]))
            for k, actual in zip(
                ("cuts", "early", "delayed", "differs_from_space", "p50", "p95", "p99"), gold
            ):
                if actual is not None:
                    assert int(r[k]) == actual, (k, r)
    assert not expected
    print("Validated native histograms, 540 strata and both directions per source.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=HERE.parent)
    ap.add_argument(
        "--check", action="store_true", help="Accepted for consistency. This script always checks."
    )
    opts = ap.parse_args()
    summarize()
    validate(opts.data)
