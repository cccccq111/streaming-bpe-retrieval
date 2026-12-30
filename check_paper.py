"""Validate the paper's numerical claims from the derived records using Python 3.10+."""

import csv, sys, zipfile, collections, itertools, re
from pathlib import Path
from xml.etree import ElementTree as ET

if not __debug__:
    raise RuntimeError("Enable assertions")
base = Path(__file__).resolve().parent


def rows(name):
    with (base / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sums(a, *ks):
    return tuple(sum(int(i[k]) for i in a) for k in ks)


def fmt(z):
    return f"{int(z):,}"


def pct(z):
    return f"{float(z):.2f}"


w = rows("extended_guard/witnesses.csv")
domain = {(c, b) for c in range(33, 127) if not chr(c).isalnum() for b in [10, 13]}
assert len(domain) == 64 and 94 * 6 - len(domain) == 500
for name in ["qwen", "tulu"]:
    sub = [r for r in w if r["target"] == name]
    assert len(sub) == 64 and sums(sub, "preserved_left") == (9,)
    assert {(int(t["left_hex"], 16), int(t["first_right_hex"], 16)) for t in sub} == domain
    for r in sub:
        assert r["full_ids"] != r["left_ids"] + " " + r["right_ids"]
x = rows("extended_guard/inventory.csv")
x = [r for r in x if r["scope"] == "all" and r["guard"] == "G2"]
assert sums(x, "ids", "internal_positions", "matching_positions") == (330179, 1805684, 0)
z = [r for r in rows("extended_guard/edges.csv") if "vetoed" not in r["region"]]
assert sums(z, "checks", "vector_errors", "prefix_errors") == (156000, 0, 0)
a = [x for x in rows("probe/probe.csv") if x["workload"] != "synthetic"]
assert sums(
    a, "cases", "per_id_errors", "aligned_errors", "guarded_errors", "per_id_errors_without_splits"
) == (32484, 24827, 24432, 0, 22715)
tab1 = [["Per ID", "24,827", "—", "—", "—", "—"], ["Scalar", "24,432", "—", "—", "—", "—"]]
c = rows("extended_guard/summary.csv")
st = rows("extended_guard/strata.csv")
for t in c:
    z = [i for i in st if (i["dataset"], i["guard"]) == (t["dataset"], t["guard"])]
    for k in "cuts active final_errors cases source_bytes early_bytes early_singletons early_singleton_bytes".split():
        assert sums(z, k) == (int(t[k]),)
    assert int(t["final_errors"]) == 0
    if t["dataset"] == "all":
        pct1, pct2 = [
            100 * int(t[m]) / int(t["source_bytes"])
            for m in ["early_bytes", "early_singleton_bytes"]
        ]
        tab1.append([t["guard"], "0", fmt(t["active"]), fmt(t["cuts"]), pct(pct1), pct(pct2)])
assert tab1[-1] == ["G2", "0", "31,656", "8,375,454", "99.33", "52.12"]
pending = {x["rule"]: x for x in rows("online/arrival_summary.csv")}
for k, p95 in zip(("G0", "G1", "G2", "All564"), (298, 130, 43, 34)):
    assert (int(pending[k]["arrivals"]), int(pending[k]["p95"])) == (8763946, p95)
for row in tab1[2:]:
    row[2] = pending[row[0]]["p95"]
allpairs = rows("online/all_pairs.csv")
e, ct, ee, sb, total = sums(allpairs, "errors", "cuts", "early", "singleton_bytes", "bytes")
assert e == 6318 and ct == 8375454 + 248534
tab1.insert(
    2,
    [
        "All 564",
        fmt(e),
        pending["All564"]["p95"],
        fmt(ct),
        pct(100 * ee / total),
        pct(100 * sb / total),
    ],
)
b = rows("domain_study/paired.csv")
tab2 = []
for k, label in zip(
    ["wiki", "gsm8k", "finqa", "code", "multi", "stress", "all"],
    ["WikiText-2", "GSM8K", "FinQA", "Code", "Multilingual", "Stress", "All groups"],
):
    q = {r["metric"]: r for r in b if r["domain"] == k}
    tab2.append(
        [label, fmt(q["active_pct"]["documents"])]
        + [pct(q[a][v]) for a in ("early_byte_pct", "singleton_byte_pct") for v in ("G0", "G2")]
    )
lin = rows("extended_guard/linear.csv")
seeds = rows("extended_guard/linear_seeds.csv")
assert len(seeds) == 11 and sums(lin, "cases", "final_errors") == (19008, 0)
assert sums(rows("perturbation/summary.csv"), "cases", "guarded_errors") == (19008, 0)
for r in lin:
    n = int(r["replicates"])
    assert int(r["cuts"]) == 418224 * n and int(r["early_bytes"]) == 3244500 * n
    q = 1 - int(r["pct"]) / 100
    assert abs(420 + q * (1500820 - 420) - float(r["expected_bytes_per_replicate"])) < 0.001
    assert abs(float(r["observed_pct"]) - float(r["expected_pct"])) < 0.050
for r in rows("perturbation/predictions.csv"):
    q = 1 - int(r["pct"]) / 100
    assert (
        abs(100 * (24 * q + q * q * (1041910 - 24)) / 3285312 - float(r["expected_singleton_pct"]))
        < 1e-6
    )
z = rows("retrieval/queries.csv")
assert len(z) == 18684 and len({(t["domain"], t["index"]) for t in z}) == 1038
tab3 = []
names = {"gpt": "GPT-2", "tulu": "Tulu", "qwen": "Qwen"}
for s, t in itertools.permutations(("gpt", "qwen", "tulu"), 2):
    sub = [v for v in z if v["source"] == s and v["target"] == t]
    assert len(sub) == 3114
    scores = [
        sums([u for u in sub if u["arm"] == a], "top1_changed", "overlap10")
        for a in ["per_id", "aligned", "G2"]
    ]
    assert scores[-1] == (0, 10380)
    tab3.append(
        [names[s] + " to " + names[t], "1,038"]
        + [fmt(m[0]) for m in scores]
        + [pct(10 * scores[1][1] / 1038)]
    )
assert [
    sums([u for u in z if u["arm"] == a], "top1_changed", "overlap10")
    for a in ["per_id", "aligned", "G2"]
] == [(1261, 49037), (1190, 49671), (0, 62280)]
tab3.append(["All directions", "6,228", "1,261", "1,190", "0", "79.75"])
ap = rows("online/all_pairs_search.csv")
assert len(ap) == 6228 and sums(ap, "top1_changed", "ordered_changed") == (165, 1069)
for row, (s, t) in zip(
    tab3, list(itertools.permutations(("gpt", "qwen", "tulu"), 2)) + [(None, None)]
):
    r = [x for x in ap if not s or (x["source"], x["target"]) == (s, t)]
    row[4:] = [fmt(sums(r, "top1_changed")[0]), row[4]]
assert [x[4] for x in tab3] == ["85", "80", "0", "0", "0", "0", "165"]
h = rows("finqa_holdout/summary.csv")
iv = rows("finqa_holdout/intervals.csv")
tab4 = []
for i, (label, n) in enumerate(
    zip(["None", "Same page", "Same report", "Same issuer"], [222, 452, 463, 463])
):
    v = [z for z in h if z["arm"] == "aligned"][i]
    g = [z for z in h if z["arm"] == "G2"][i]
    assert int(v["top1_changes"]) == n and g["top1_changes"] == "0" and int(v["cases"]) == 1230
    assert iv[i]["aligned_metric"] == v["setting"] + "_pct" and iv[i]["issuer_groups"] == "70"
    interval = "–".join(pct(iv[i][k]) for k in ("lo", "hi"))
    cand = fmt(v["min_candidates"])
    if v["min_candidates"] != v["max_candidates"]:
        cand += "–" + fmt(v["max_candidates"])
    tab4.append([label, cand, fmt(n), pct(100 * n / 1230), interval, "0"])

tab5 = []
pgr = rows("page_retrieval/summary.csv")
for aa, bb in list(itertools.permutations(("gpt", "qwen", "tulu"), 2)) + [("all", "all")]:
    vals = {v["arm"]: v for v in pgr if (v["source"], v["target"]) == (aa, bb)}
    assert len(vals) == 5
    for metric in ("top1", "top10"):
        assert vals["ref"][metric] == vals["G2"][metric] == vals["All564"][metric]
        assert vals["aligned"][metric] == vals["per_id"][metric]
    tab5.append(
        [
            names[aa] + " to " + names[bb] if aa != "all" else "All directions",
            fmt(vals["ref"]["cases"]),
        ]
        + [fmt(vals[m][k]) for k in ("top1", "top10") for m in ("G2", "per_id")]
    )
assert tab5[-1][1:] == ["6,144", "2,098", "1,783", "4,302", "3,930"]


def docx_tables(path):
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(path) as f:
        tables = ET.fromstring(f.read("word/document.xml")).findall(".//w:tbl", ns)
    for table in tables:
        yield [
            [
                "".join(t.text or "" for t in cell.findall(".//w:t", ns))
                for cell in row.findall("w:tc", ns)
            ]
            for row in table.findall("w:tr", ns)[1:]
        ]


def tex_cell(text):
    # The supplied manuscript uses ordinary six-column tables with one header row.
    text = re.sub(
        r"\\(?:toprule|midrule|bottomrule|hline|colrule|botrule|addlinespace)\b(?:\[[^]]*\])?",
        "",
        text,
    )
    text = re.sub(r"\\(?:textbf|textit|mathrm|textrm|textnormal|bfseries|bf|it|rm)\b", "", text)
    text = re.sub(r"\\(?:to|rightarrow)\b|→", " to ", text)
    text = text.replace(r"\textemdash", "—").replace(r"\textendash", "–")
    text = text.replace("---", "—").replace("--", "–")
    text = re.sub(r"\\[,;! ]", "", text)
    text = text.translate(str.maketrans({"~": " ", "{": "", "}": "", "$": ""}))
    return " ".join(text.split())


def tex_tables(path):
    # Read literal table cells only. No TeX commands are executed.
    source = re.sub(r"(?<!\\)%[^\n]*", "", path.read_text("utf-8-sig"))
    pattern = r"\\begin\{(tabular\*?)\}(.*?)\\end\{\1\}"
    for _, body in re.findall(pattern, source, re.DOTALL):
        rows = []
        for entry in re.split(r"\\\\(?:\s*\[[^]]*\])?", body):
            if "&" not in entry:
                continue
            cells = [tex_cell(x) for x in entry.split("&")]
            assert len(cells) == 6, ("Expected six table columns", cells)
            rows.append(cells)
        yield rows[1:]


if len(sys.argv) > 1:
    path = Path(sys.argv[1])
    readers = {".tex": tex_tables, ".docx": docx_tables}
    if len(sys.argv) != 2 or path.suffix.lower() not in readers:
        raise SystemExit("Usage: python check_paper.py [article.tex | article.docx]")
    tables = list(readers[path.suffix.lower()](path))
    assert len(tables) == 5, ("Expected five article tables", len(tables))
    for i, (wanted, got) in enumerate(zip([tab1, tab2, tab3, tab4, tab5], tables), 1):
        assert wanted == got, (f"Table {i}", wanted, got)
    print("All five manuscript tables agree with the records.")
print("Reconciled counterexamples, scan, restart, perturbation and retrieval records.")

pf = {(x["guard"], x["group"]): x for x in rows("prefinal/prefinal.csv")}
u = pf["G2", "all"]
assert tuple(
    int(u[k]) for k in ("strict_bytes", "source_bytes", "strict_active", "streams", "first_by_half")
) == (30632419, 30863103, 15810, 16242, 15762)
for k, expected in [
    (("G2", "all"), "99.25"),
    (("G0", "all"), "97.21"),
    (("G2", "no_stress"), "99.44"),
]:
    y = pf[k]
    assert pct(100 * int(y["strict_bytes"]) / int(y["source_bytes"])) == expected
assert sums(
    [
        x
        for x in rows("extended_guard/summary.csv")
        if x["guard"] == "G1" and x["dataset"] in ("sample", "expanded")
    ],
    "cases",
    "final_errors",
) == (3456, 0)
print("Last-arrival sensitivity and G1 endpoint counts verified.")

pan = rows("panel/manifest.csv")
assert collections.Counter(x["source"] for x in pan) == {
    "go": 384,
    "cpython": 384,
    "tldr2": 320,
    "generator": 230,
}
assert len({x["sha256"] for x in pan}) == 1318
assert [int(x["index"]) for x in pan] == list(range(1318))
assert sum(int(r["cases_with_split_scalar"]) for r in a) == 2112
g = rows("domain_study/g2_profile.csv")
assert [int(x["active"]) for x in g if x["domain"] in ("all", "stress")] == [5276, 92]
print("Verified file manifest, activity and scalar boundary totals")
