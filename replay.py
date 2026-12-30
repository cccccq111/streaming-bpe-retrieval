"""Run numerical checks against the files in this package. Python 3.10+."""

import argparse, concurrent.futures, sys, subprocess, os
from pathlib import Path

BASE = Path(__file__).resolve().parent


def group(seq):
    for script, params in seq:
        cmd = [sys.executable, "-B", "-X", "utf8", str(BASE / (script + ".py"))] + params
        t = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        if t.returncode:
            print(t.stdout[-500:], t.stderr[-1200:], flush=True)
            raise RuntimeError(script)
        print("Verified", script, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--assets",
        type=Path,
        help="Also verify native tokenizer and ranking computations with seven rebuilt inputs",
    )
    parser.add_argument(
        "--article", type=Path, help="Optional path to the LaTeX (.tex) or Word (.docx) manuscript"
    )
    parser.add_argument("--parallel", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    check = ["--check"]
    seq = [
        ("check_paper", [str(args.article.resolve())] if args.article else []),
        ("packing/check_records", []),
        ("verify_text", []),
        ("verify_plots", []),
        ("retrieval/verify_ranks", []),
        ("retrieval/check", check),
        ("domain_study/summarize", check),
        ("domain_study/paired", check),
        ("online/check", []),
        ("finqa_holdout/check", check),
        ("page_retrieval/check", check),
        ("verify_claims", []),
        ("delta_comparison/check", ["--data", str(BASE)]),
        ("gigatoken_comparison/check", []),
    ]
    groups = [seq]
    if args.assets:
        root = str(args.assets.resolve())
        opt = ["--assets", root, "--check"]
        groups.extend(
            [
                [(n, opt) for n in s]
                for s in [
                    ["probe/probe", "domain_study/extract", "domain_study/g2_extract"],
                    ["retrieval/retrieve", "retrieval/public_subset"],
                    [
                        "extended_guard/inventory",
                        "extended_guard/edges",
                        "extended_guard/guard",
                        "packing/packing",
                        "prefinal/prefinal",
                    ],
                    ["online/examples", "online/arrivals", "online/nearest", "online/expose"],
                    ["targets/target", "finqa_holdout/rerank", "page_retrieval/page"],
                    ["perturbation/resegment", "perturbation/predict", "extended_guard/linear"],
                ]
            ]
        )
        groups[-1].append(("perturbation/curve", [root, "--check"]))
        for script in ("gigatoken_comparison/compare", "delta_comparison/delta"):
            groups.append([(script, opt + ["--workers", "1"])])
    with concurrent.futures.ThreadPoolExecutor(args.parallel) as pool:
        list(pool.map(group, groups))
    print("All requested checks passed.")
