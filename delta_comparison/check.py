"""Reconcile the Appendix S4 comparison using only the Python standard library."""

import argparse
import csv
import io
import itertools
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ("gpt", "qwen", "tulu")
SIZES = dict(wiki=2048, gsm8k=1024, finqa=1024, code=768, multi=320, stress=230)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pair_check():
    # Use disjoint ASCII sets, independently of the class lookup in delta.py.
    letters = set(range(65, 91)) | set(range(97, 123))
    digits = set(range(48, 58))
    graphic = set(range(33, 127))
    other = graphic - letters - digits
    space = {9, 10, 11, 12, 13, 32}
    u = set(itertools.product(graphic, space))
    excluded = set(itertools.product(other, (10, 13)))
    wider = (u - excluded) | set(itertools.product(letters, digits | (other - {39})))
    wider |= set(itertools.product(digits, letters | other)) | set(itertools.product(other, digits))
    assert (len(u), len(u - excluded), len(wider)) == (564, 500, 3792)
    cells = read(HERE / "pairs.csv")
    assert len(cells) == 10000
    assert {(int(r["left"]), int(r["right"])) for r in cells} == set(
        itertools.product(graphic | space, repeat=2)
    )
    hidden = defaultdict(set)
    for r in cells:
        p = int(r["left"]), int(r["right"])
        assert int(r["in_U"]) == (p in u)
        assert int(r["s4_ascii"]) == (p in wider)
        assert r["s4_w"] == r["g2"] and int(r["g2"]) == (p in u - excluded)
        if p in u:
            for dst in MODELS:
                assert int(r[dst + "_valid"]) == (dst == "gpt" or p not in excluded)
                assert r[dst + "_valid"] == r[dst + "_test_equal"]
                if int(r[dst + "_internal"]):
                    hidden[dst].add(p)
    assert not hidden["gpt"]
    assert hidden["qwen"] == hidden["tulu"] == excluded - {(ord(c), 13) for c in "<@^~"}
    print("3,792 ASCII transitions. All 500 positive decisions within U coincide with G2.")
    return wider


def prefix_check(wider):
    prefixes = read(HERE / "prefixes.csv")
    seen = set()
    ids = set()
    marked = 0
    for r in prefixes:
        item = r["target"], int(r["added_id"])
        cut = int(r["cut"])
        assert (item, cut) not in seen
        seen.add((item, cut))
        ids.add(item)
        literal = bytes.fromhex(r["literal_hex"])
        assert 0 < cut < len(literal) - 1 and (literal[cut - 1], literal[cut]) in wider
        assert all(33 <= c <= 126 for c in literal)
        assert r["prefix"] == r["split_prefix"]
        assert r["complete"] == r["added_id"] and r["complete"] != r["split_complete"]
        marked += int(r["special"])
    assert (len(seen), len(ids), marked) == (1306, 279, 1292)
    print("1,306 literal-prefix probes, including 1,292 with special=true.")


def compute(root):
    data = read(HERE / "documents.csv")
    sizes = Counter()
    trace = {}
    eligible = {}
    counts = defaultdict(Counter)
    for r in data:
        d, i, s, t = r["group"], r["index"], r["source"], r["target"]
        stream = s, d, i
        sizes[s, t, d] += 1
        n = int(r["bytes"])
        flag = bool(int(r["eligible"]))
        assert eligible.setdefault((d, i), flag) == flag
        fields = {k: v for k, v in r.items() if k != "target" and not k.endswith("_error")}
        assert trace.setdefault(stream, fields) == fields
        assert r["s4w_raw"] == r["s4w_visible"] == r["g2_cuts"]
        assert int(r["s4w_error"]) == 0
        if flag:
            assert int(r["s4a_raw"]) - int(r["s4a_visible"]) == int(r["s4a_hidden"])
            assert int(r["s4a_visible"]) >= int(r["s4w_visible"])
            assert int(r["s4a_early"]) >= int(r["s4w_early"])
            assert int(r["s4a_single"]) >= int(r["s4w_single"])
        else:
            assert all(not v for k, v in r.items() if k.startswith("s4a_"))
        tests = [("all", "s4w")]
        if flag:
            tests += [("ascii", "s4w"), ("ascii", "s4a")]
        for panel, arm in tests:
            cuts, raw, early, single = [
                int(r[arm + "_" + k]) for k in ("visible", "raw", "early", "single")
            ]
            assert 0 <= single <= early < n and 0 <= cuts < int(r["ids"])
            assert bool(cuts) == bool(early)
            err = int(r["s4w_error" if arm == "s4w" else "s4a_visible_error"])
            rawerr = int(r["s4w_error" if arm == "s4w" else "s4a_raw_error"])
            for a, b, domain in (
                (s, t, d),
                (s, t, "all"),
                ("all", "all", d),
                ("all", "all", "all"),
            ):
                counts[panel, arm, a, b, domain].update(
                    cases=1,
                    source_bytes=n,
                    raw_cuts=raw,
                    visible_cuts=cuts,
                    hidden=raw - cuts,
                    active=int(cuts > 0),
                    early_bytes=early,
                    singleton_bytes=single,
                    raw_errors=rawerr,
                    visible_errors=err,
                )
    assert (
        len(data)
        == len({(x["source"], x["target"], x["group"], x["index"]) for x in data})
        == 32484
    )
    assert sizes == {
        (s, t, d): n for s, t in itertools.permutations(MODELS, 2) for d, n in SIZES.items()
    }
    assert len(trace) == 16242 and len(eligible) == 5414 and sum(eligible.values()) == 4352
    if root is not None:
        native = read(root / "online/streams.csv")
        assert len(native) == len(trace)
        for r in native:
            original = trace[r["source"], r["group"], r["index"]]
            for a, b in (
                ("bytes", "bytes"),
                ("ids", "ids"),
                ("cuts_G2", "g2_cuts"),
                ("early_G2", "s4w_early"),
            ):
                assert original[b] == r[a]
        for r in read(root / "extended_guard/strata.csv"):
            if r["dataset"] == "all" and r["guard"] == "G2":
                metrics = counts["all", "s4w", r["source"], r["target"], r["group"]]
                assert metrics["singleton_bytes"] == int(r["early_singleton_bytes"])
    results = []
    for (panel, arm, s, t, d), x in sorted(counts.items()):
        out = dict(panel=panel, arm=arm, source=s, target=t, group=d, **x)
        for k in ("early", "singleton"):
            out[k + "_pct"] = round(100 * x[k + "_bytes"] / x["source_bytes"], 6)
        results.append(out)
        if s == d == "all":
            print(out)
    return results


def verify(root, check=True):
    prefix_check(pair_check())
    summary = compute(root)
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(summary)
    dest = HERE / "summary.csv"
    if check:
        assert dest.read_text(encoding="utf-8-sig") == f.getvalue()
    else:
        dest.write_bytes(f.getvalue().encode())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Additionally compare the sibling G2 records")
    parser.add_argument("--check", action="store_true", help="Checks are always read-only")
    verify(parser.parse_args().data)
