"""Independent standard-library checks of the measurements in the text and tables."""

import csv, collections
from pathlib import Path

P = Path(__file__).resolve().parent


def get(file):
    with (P / file).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sums(rows, fields):
    return tuple(sum(int(x[k]) for x in rows) for k in fields.split())


def main():
    if not __debug__:
        raise ValueError("Run with assertions enabled.")
    rules = ["G0", "G1", "G2", "All564"]
    streams = get("streams.csv")
    assert len(streams) == len({(t["source"], t["group"], t["index"]) for t in streams}) == 16242
    assert sums(streams, "ids bytes") == (8763946, 30863103)
    for r in streams:
        for key, reverse in [("peak_", True), ("cuts_", False), ("early_", False)]:
            v = [int(r[key + k]) for k in rules]
            assert v == sorted(v, reverse=reverse)
    mainrows = [r for r in get("../extended_guard/summary.csv") if r["dataset"] == "all"]
    for r in mainrows:
        for key in ("cuts", "early"):
            assert 2 * sums(streams, key + "_" + r["guard"])[0] == int(
                r["early_bytes" if key == "early" else "cuts"]
            )
    hist = get("pending.csv")
    data = get("arrival_summary.csv")
    for r in data:
        h = [(int(x["bytes"]), int(x["arrivals"])) for x in hist if x["rule"] == r["rule"]]
        assert h == sorted(h)
        assert sum(v for k, v in h) == int(r["arrivals"]) == 8763946 and sum(
            k * v for k, v in h
        ) == int(r["sum_bytes"])
        assert (
            int(r["max"])
            == max(int(z["peak_" + r["rule"]]) for z in streams)
            == max(k for k, v in h)
        )
        for pct in (50, 90, 95, 99):
            bound = int(r["p" + str(pct)])
            assert (
                100 * sum(v for k, v in h if k < bound)
                < 8763946 * pct
                <= 100 * sum(v for k, v in h if k <= bound)
            )
    assert [int(r["p95"]) for r in data] == [298, 130, 43, 34]
    assert [int(r["p99"]) for r in data] == [1208, 420, 120, 92]
    z = get("all_pairs.csv")
    assert sums(z, "cases active bytes cuts early singleton_bytes extra_cuts exposed errors") == (
        32484,
        31702,
        61726206,
        8623988,
        61384636,
        32319840,
        248534,
        6558,
        6318,
    )
    assert all(int(x["errors"]) == 0 for x in z if x["source"] != "gpt")
    assert (
        2 * sums(streams, "early_All564")[0] == 61384636
        and 2 * sums(streams, "cuts_All564")[0] == 8623988
    )
    obs = get("all_pairs_search.csv")
    k = lambda x: (x["source"], x["target"], x["domain"], x["index"])
    ref = {
        k(x): x
        for x in get("../retrieval/top10.csv")
        if x["arm"] == "G2" and x["domain"] != "question"
    }
    assert len(ref) == len(obs) == 6228 and set(ref) == {k(x) for x in obs}
    for x in obs:
        a = [int(ref[k(x)]["ref" + str(i)]) for i in range(1, 11)]
        b = [int(x["rank" + str(i)]) for i in range(1, 11)]
        assert len(set(b)) == 10 and min(b) >= 0 and max(b) < 4146
        assert (a[0] != b[0], len(set(a) & set(b)), a != b) == tuple(
            int(x[n]) for n in ("top1_changed", "overlap10", "ordered_changed")
        )
        if x["vector_error"] == "0":
            assert a == b
    assert sums(obs, "vector_error top1_changed overlap10 ordered_changed") == (
        1256,
        165,
        60526,
        1069,
    )
    assert [
        (s, t, sums([x for x in obs if k(x)[:2] == (s, t)], "top1_changed")[0])
        for s, t in sorted({k(x)[:2] for x in obs})
    ] == [
        ("gpt", "qwen", 85),
        ("gpt", "tulu", 80),
        ("qwen", "gpt", 0),
        ("qwen", "tulu", 0),
        ("tulu", "gpt", 0),
        ("tulu", "qwen", 0),
    ]
    for kind in ["native", "expanded"]:
        subset = [x for x in get("lookahead.csv") if x["segmentation"] == kind]
        assert sums(subset, "cuts early_bytes source_bytes") == (124989, 1568130, 1642656)
        assert sums(subset, "delayed")[0] == (0 if kind == "native" else 124989)
    assert sums(
        [x for x in get("../targets/occurrences.csv") if x["group"] == "all"],
        "extra_visible extra_hidden four_visible four_hidden",
    ) == (226, 247856, 0, 0)
    for k0, n in [("native500", 0), ("native504", 0), ("native564", 226), ("expanded564", 248082)]:
        assert sums(
            [x for x in get("../targets/coverage.csv") if x["group"] == "all" and x["rule"] == k0],
            "cases final_errors extra_cuts",
        ) == (10828, 0, n)
    pairs = get("expanded.csv")
    assert len(pairs) == len({k(x) for x in pairs}) == 10828
    assert sums(
        pairs, "bytes g2_cuts native_cuts expanded_cuts g2_error native_error expanded_error"
    ) == (20575401, 2791818, 2792044, 3039900, 0, 0, 6318)
    paired = {}
    for x in pairs:
        assert int(x["g2_cuts"]) <= int(x["native_cuts"]) <= int(x["expanded_cuts"])
        assert int(x["expanded_error"]) == int(x["expanded_cuts"] != x["native_cuts"])
        paired[k(x)] = int(x["expanded_error"])
    search = get("expanded_search.csv")
    assert len(search) == len({k(x) for x in search}) == 2076
    assert sums(search, "vector_error top1_changed overlap10 ordered_changed") == (
        1256,
        165,
        19006,
        1069,
    )
    for src, n in [("qwen", 80), ("tulu", 85)]:
        assert sums([x for x in pairs if x["source"] == src], "expanded_error") == (3159,)
        assert sums([x for x in search if x["source"] == src], "top1_changed") == (n,)
    for x in search:
        assert int(x["vector_error"]) == paired[k(x)]
        a = [int(ref[k(x)]["ref" + str(i)]) for i in range(1, 11)]
        b = [int(x["rank" + str(i)]) for i in range(1, 11)]
        assert len(set(b)) == 10 and min(b) >= 0 and max(b) < 4146
        assert (a[0] != b[0], len(set(a) & set(b)), a != b) == tuple(
            int(x[n]) for n in ("top1_changed", "overlap10", "ordered_changed")
        )
        if not paired[k(x)]:
            assert a == b
    assert all(r["errors"] == r["exposed"] for r in z if r["source"] == "gpt")
    print("Verified suffix distributions, control vectors, nearest neighbours and visibility.")


if __name__ == "__main__":
    main()
