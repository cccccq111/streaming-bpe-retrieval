"""Recreate Orange tabular inputs and the three article figures. See README.md."""

from pathlib import Path
import sys, csv, collections, argparse
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from matplotlib.font_manager import get_font_names
from matplotlib.lines import Line2D

P = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", type=Path, default=P / "figures")
ap.add_argument(
    "--orange",
    action="store_true",
    help="Read every generated table using Orange3 and use Orange columns for plotting.",
)
args = ap.parse_args()
D = args.out
D.mkdir(exist_ok=True, parents=True)
W = D / "Orange"
W.mkdir(exist_ok=True)
if args.orange:
    import Orange
    from Orange.data import Table

    print("Orange", Orange.__version__)


def rows(file):
    with (P / file).open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def frame(name, header, values, discrete=()):
    path = W / (name + ".tab")
    with path.open("w", encoding="utf8", newline="") as f:
        z = csv.writer(f, delimiter="\t", lineterminator="\n")
        z.writerow(header)
        z.writerow(["d" if h in discrete else "c" for h in header])
        z.writerow([""] * len(header))
        z.writerows(values)
    if args.orange:
        table = Table.from_file(str(path))
        assert len(table) == len(values)
        assert tuple(x.name for x in table.domain.attributes) == tuple(header)
        assert not table.has_missing()
    cols = {}
    for i, h in enumerate(header):
        expect = np.asarray([v[i] for v in values], dtype=str if h in discrete else float)
        if args.orange:
            x = table.get_column(h)
            if h in discrete:
                x = np.asarray(table.domain[h].values)[x.astype(int)]
                assert np.array_equal(expect, x)
            else:
                np.testing.assert_allclose(expect, x, atol=1e-11, rtol=1e-12)
        else:
            x = expect
        cols[h] = x
    print(name, len(values), "rows,", len(header), "columns")
    return cols


plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "Arial" if "Arial" in get_font_names() else "DejaVu Sans",
        "font.size": 9.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "lines.linewidth": 1.15,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "axes.labelpad": 4,
        "path.simplify": False,
    }
)


def save(f, n):
    for fmt in ("eps", "pdf", "png"):
        f.savefig(D / ("Fig%d.%s" % (n, fmt)), dpi=600, facecolor="white")
    plt.close(f)


def panel(ax, x=-0.03, y=1.06, j=0):
    ax.text(
        x,
        y,
        "(a)" if j == 0 else "(b)",
        fontweight="bold",
        transform=ax.transAxes,
        va="bottom",
        fontsize=9.5,
    )


def legend(fig, ax, cols, y=1.0):
    fig.legend(
        *ax.get_legend_handles_labels(),
        ncol=cols,
        loc="upper center",
        bbox_to_anchor=(0.53, y),
        handlelength=2.6,
        columnspacing=1.8,
        handletextpad=0.58,
    )


hist = rows("online/pending.csv")
streams = rows("online/streams.csv")
rules = ["G0", "G1", "G2", "All564"]
records = []
for j, pop in enumerate(("arrivals", "streams")):
    for rule in rules:
        if j == 0:
            a = {int(x["bytes"]): int(x["arrivals"]) for x in hist if x["rule"] == rule}
        else:
            a = collections.Counter(int(r["peak_" + rule]) for r in streams)
        n = sum(a.values())
        assert n == [8763946, 16242][j] and min(a) >= 1
        total = n
        for z in sorted(set(a) | {1}):
            records.append([pop, rule, z, total, n, 100 * total / n])
            total -= a.get(z, 0)
        assert total == 0
s = frame(
    "Fig1",
    ["population", "rule", "threshold", "at_least", "total", "percentage"],
    records,
    ("population", "rule"),
)
fig, axs = plt.subplots(1, 2, figsize=(6.75, 3.53))
fig.subplots_adjust(left=0.114, right=0.965, top=0.809, bottom=0.168, wspace=0.30)
styles = [
    ("#555555", (0, (4.5, 1.8)), 1.26),
    ("#303030", (0, (1.2, 1.7)), 1.33),
    ("#000000", "-", 1.25),
    ("#666666", (0, (6, 1.6, 1.5, 1.6)), 0.91),
]
for j, ax in enumerate(axs):
    ax.set_xscale("log")
    ax.set_yscale("log")
    for rule, (col, ls, lw) in zip(rules, styles):
        m = (s["population"] == ["arrivals", "streams"][j]) & (s["rule"] == rule)
        xx = s["threshold"][m]
        yy = s["percentage"][m]
        assert xx[0] == 1 and yy[0] == 100 and min(yy) > [0.000008, 0.004][j]
        ax.step(
            xx,
            yy,
            where="pre",
            color=col,
            ls=ls,
            lw=lw,
            label="All 564" if rule == "All564" else rule,
            zorder=4 if rule == "G2" else 2,
        )
    ticks = [0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100] if not j else [0.01, 0.1, 1, 10, 100]
    ax.set(
        xlim=(1, 11500),
        ylim=([0.000008, 0.004][j], 146),
        xticks=[1, 10, 100, 1000, 10000],
        xticklabels=["1", "10", "100", "1,000", "10,000"],
        yticks=ticks,
        yticklabels=[("%0.5f" % i).rstrip("0").rstrip(".") for i in ticks],
        xlabel=["Pending bytes per arrival", "Peak pending bytes per stream"][j],
    )
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_locator(NullLocator())
    panel(ax, j=j, y=1.015)
axs[0].set_ylabel("At or above threshold (%)")
legend(fig, axs[0], 4, 0.995)
save(fig, 1)
paired = rows("domain_study/paired.csv")
dom = ["wiki", "gsm8k", "finqa", "code", "multi", "stress"]
labels = ["WikiText-2", "GSM8K", "FinQA", "Source code", "Multilingual", "Stress"]
vals = []
for measure in ["early_doc_mean_pct", "singleton_doc_mean_pct"]:
    for g in dom:
        (v,) = [x for x in paired if x["domain"] == g and x["metric"] == measure]
        for k in ["G0", "G2"]:
            vals.append(
                [measure, g, k, int(v["documents"]), *[float(v[k + q]) for q in ["", "_lo", "_hi"]]]
            )
s = frame(
    "Fig2",
    ["measure", "group", "rule", "documents", "mean", "lo", "hi"],
    vals,
    ("measure", "group", "rule"),
)
fig, axs = plt.subplots(1, 2, figsize=(6.75, 3.28), sharey=True)
fig.subplots_adjust(left=0.158, right=0.973, top=0.817, bottom=0.18, wspace=0.17)
for j, ax in enumerate(axs):
    for k, dy, sym, c in [("G0", 0.123, "o", "#494949"), ("G2", -0.123, "s", "black")]:
        m = (s["measure"] == ["early_doc_mean_pct", "singleton_doc_mean_pct"][j]) & (s["rule"] == k)
        assert list(s["group"][m]) == dom
        x = s["mean"][m]
        ax.errorbar(
            x,
            5 - np.arange(6) + dy,
            xerr=[x - s["lo"][m], s["hi"][m] - x],
            fmt=sym,
            ms=4.5,
            mfc="white" if k == "G0" else c,
            mec=c,
            color=c,
            mew=1,
            elinewidth=1,
            capsize=2.3,
            label=k,
        )
    ax.set(
        xticks=[0, 20, 40, 60, 80, 100],
        xlim=(-2, 103),
        ylim=(-0.47, 5.50),
        yticks=np.arange(6)[::-1],
        yticklabels=labels,
        xlabel=["Early coverage (%)", "Singleton coverage (%)"][j],
    )
    panel(ax, j=j, y=1.016)
legend(fig, axs[1], 2)
save(fig, 2)
a = rows("perturbation/predictions.csv")
b = rows("extended_guard/linear.csv")
v = rows("perturbation/summary.csv")
f0 = int(a[0]["baseline_first_byte_singletons"])
B0 = int(v[0]["early_singleton_bytes"])
N = int(v[0]["source_bytes"])
B2 = int(b[0]["baseline_B_per_replicate"])
F2 = int(b[0]["fixed_F_per_replicate"])
offsets = [int(r["sum_byte_offsets"]) for r in rows("perturbation/offsets.csv")]
p = np.linspace(0, 1, 2001)
q = 1 - p
curves = [
    q * np.polynomial.polynomial.polyval(p, offsets),
    np.full(p.shape, int(b[0]["early_bytes"])),
    q * q * (B0 - f0) + q * f0,
    q * (B2 - F2) + F2,
]
keys = ["probability_pct", "G0_early", "G2_early", "G0_single", "G2_single"]
model = frame("Fig3_model", keys, list(zip(100 * p, *[100 * i / N for i in curves])))
values = []
for i, (g, h, r) in enumerate(zip(a, b, v)):
    assert int(g["pct"]) == int(h["pct"]) == int(r["pct"]) == 25 * i
    obs = [
        100 * int(z[m]) / int(z["source_bytes"])
        for m in ("early_bytes", "early_singleton_bytes")
        for z in (r, h)
    ]
    assert (
        abs(obs[0] - float(g["observed_early_pct"])) <= 5.01e-7
        and abs(obs[2] - float(g["observed_singleton_pct"])) <= 5.01e-7
        and abs(obs[3] - float(h["observed_pct"])) <= 5.01e-7
    )
    for name, w in zip(
        keys[1:], [g["expected_early_pct"], obs[1], g["expected_singleton_pct"], h["expected_pct"]]
    ):
        assert abs(model[name][i * 500] - float(w)) <= 5.01e-7
    values.append([int(g["pct"]), *obs])
data = frame("Fig3_observed", keys, values)
fig, axs = plt.subplots(1, 2, figsize=(6.75, 3.1))
fig.subplots_adjust(left=0.098, right=0.974, top=0.799, bottom=0.186, wspace=0.324)
for j, ax in enumerate(axs):
    for k in [0, 1]:
        c = ["#434343", "black"][k]
        name = keys[2 * j + k + 1]
        ax.plot(
            model[keys[0]],
            model[name],
            "--" if k == 0 else "-",
            color=c,
            label="G%d model" % (k * 2),
        )
        ax.plot(
            data[keys[0]],
            data[name],
            "o" if not k else "s",
            ms=5.0 if not k else 3.4,
            mfc="white" if not k else "black",
            mec=c,
            mew=0.95,
            clip_on=False,
            label="G%d data" % (k * 2),
        )
    ax.set(
        xlabel="Expansion probability (%)",
        ylabel="Early bytes (%)" if not j else "Singleton bytes (%)",
        xticks=[0, 25, 50, 75, 100],
        xlim=(-2, 103),
        ylim=(-2, 104) if j == 0 else (-1, 50),
    )
    panel(ax, j=j, y=1.022)
legend(fig, axs[1], 4)
save(fig, 3)
