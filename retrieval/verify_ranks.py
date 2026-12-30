"""Verify all reported neighbours from the supplied ranked gallery indices. Python 3.10+."""

from pathlib import Path
import csv, collections, random, statistics

P = Path(__file__).resolve().parent
assert __debug__


def read(path):
    with (P / path).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def key(z):
    return tuple(z[t] for t in ("source", "target", "domain", "index", "arm"))


def verify(prefix, n):
    gallery = read(prefix + "gallery.csv")
    assert [int(t["position"]) for t in gallery] == list(range(n))
    idx = {(t["group"], t["index"]) for t in gallery}
    assert len(idx) == n
    rows = read(prefix + "queries.csv")
    if not prefix:
        rows += read("question_only.csv")
    data = {key(t): t for t in rows}
    assert len(data) == len(rows)
    seen = set()
    for row in read(prefix + "top10.csv"):
        k = key(row)
        z = data[k]
        assert k not in seen and (("gsm8k" if k[2] == "question" else k[2]), k[3]) not in idx
        seen.add(k)
        a, b = ([int(row[t + str(i + 1)]) for i in range(10)] for t in ("ref", "rank"))
        assert len(set(a)) == len(set(b)) == 10 and 0 <= min(a + b) <= max(a + b) < n
        assert (a[0] != b[0]) == int(z["top1_changed"]) and len(set(a) & set(b)) == int(
            z["overlap10"]
        )
        if k[-1] == "G2":
            assert a == b and z["vector_error"] == z["feature_error"] == "0"
    assert seen == data.keys()
    return data


def outcome(data, arm, domain):
    z = [
        int(t["top1_changed"])
        for k, t in data.items()
        if k[4] == arm and (k[2] == domain if domain else k[2] != "question")
    ]
    return (sum(z), len(z))


if __name__ == "__main__":
    x = verify("", 4146)
    assert outcome(x, "aligned", None) == (1190, 6228)
    assert outcome(x, "aligned", "gsm8k") == (318, 1230) and outcome(x, "aligned", "question") == (
        134,
        1230,
    )
    assert outcome(x, "G2", "question") == (0, 1230)
    assert (
        sum(
            1
            for k, t in x.items()
            if k[2] != "question"
            and k[-1] == "aligned"
            and t["vector_error"] == "1"
            and t["top1_changed"] == "0"
        )
        == 3625
    )
    pairs = collections.Counter(
        (x[k[:-1] + ("per_id",)]["top1_changed"], t["top1_changed"])
        for k, t in x.items()
        if k[2] != "question" and k[-1] == "aligned"
    )
    print("Paired changes", pairs)
    assert (pairs["1", "0"], pairs["0", "1"]) == (73, 2)
    # Keep all six conversion directions and both query versions together.
    delta = collections.defaultdict(list)
    for k, t in x.items():
        if k[-1] == "aligned" and k[2] == "gsm8k":
            changed = x[k[:2] + ("question",) + k[3:]]["top1_changed"]
            delta[k[3]].append(int(t["top1_changed"]) - int(changed))
    assert len(delta) == 205 and all(len(v) == 6 for v in delta.values())
    rng = random.Random(233907)
    scores = [sum(delta[k]) for k in sorted(delta, key=int)]
    boot = [100 * sum(rng.choices(scores, k=205)) / 1230 for _ in range(5000)]
    q = statistics.quantiles(boot, n=40, method="inclusive")
    print(
        "Full minus question-only, percentage points and 95% interval",
        *[round(t, 4) for t in (100 * sum(scores) / 1230, q[0], q[-1])],
    )
    y = verify("public_", 3276)
    print("Public subset", [(arm, outcome(y, arm, None)) for arm in ("per_id", "aligned", "G2")])
    assert outcome(y, "aligned", None) == (789, 4920) and outcome(y, "per_id", None) == (798, 4920)
    assert sum(scores) == 184 and (round(q[0], 2), round(q[-1], 2)) == (11.63, 18.13)
    assert outcome(y, "G2", None) == (0, 4920)
    print("Rank comparisons verified", len(y) + len(x))
