"""Reproduce the two examples and remove the same-ID restriction on G0."""

import csv, sys, argparse, re
from collections import Counter
from pathlib import Path
from arrivals import g, save, HERE

sys.path.insert(0, str(HERE.parent / "perturbation"))
import resegment as r


def main(root, check):
    models = {k: g.tokenizer(root, k) for k in g.NAMES}

    def ids(name, s):
        return models[name].encode(s, add_special_tokens=False).ids

    assert [ids(k, ";\n") for k in g.NAMES] == [[26, 198], [280], [280]]
    assert all(ids(k, ";") == [26] and ids(k, "\n") == [198] for k in g.NAMES)
    s = "@\r\n\t\r\n"
    assert models["tulu"].decode([31, 50718], skip_special_tokens=False) == s
    assert g.byte_table(models["tulu"])[50718] == b"\r\n\t\r\n"
    assert ids("qwen", s) == [31, 319, 4474] and ids("qwen", s[1:]) == [49618]
    assert ids("qwen", s[:1]) == [31] and ids("qwen", s[:3]) == [31, 319]
    assert [x[1] for x in models["qwen"].pre_tokenizer.pre_tokenize_str(s)] == [(0, 3), (3, 6)]
    assert all(ids("qwen", s + chr(b))[:2] == [31, 319] for b in range(128))
    pat = re.compile(rb"(?<=[a-zA-Z0-9]) (?=[a-zA-Z])")
    rows = []
    for name, source in models.items():
        table = g.byte_table(source)
        single = {u[0]: i for i, u in enumerate(table) if len(u) == 1}
        ctr = Counter()
        for key, text in r.sample(root):
            original = ids(name, text)
            raw = b"".join(map(table.__getitem__, original))
            expect = [m.start() for m in pat.finditer(raw)]
            for kind, z in [("native", original), ("expanded", [single[b] for b in raw])]:
                end = 0
                prev = None
                suspended = None
                accepted = []
                wait = 0
                for tok in z:
                    part = table[tok]
                    if suspended is not None:
                        if part[:1].isalpha():
                            accepted.append(suspended)
                            wait += 1
                        suspended = None
                    if prev and prev[-1:].isalnum() and part[0] == 32:
                        if len(part) == 1:
                            suspended = end
                        elif part[1:2].isalpha():
                            accepted.append(end)
                    end += len(part)
                    prev = part
                assert accepted == expect and end == len(raw)
                ctr[kind, "cuts"] += len(accepted)
                ctr[kind, "delayed"] += wait
                ctr[kind, "early"] += accepted[-1] if accepted else 0
                ctr[kind, "bytes"] += end
        for kind in ("native", "expanded"):
            rows.append(
                [
                    name,
                    kind,
                    ctr[kind, "cuts"] - ctr[kind, "delayed"],
                    ctr[kind, "delayed"],
                    ctr[kind, "cuts"],
                    ctr[kind, "early"],
                    ctr[kind, "bytes"],
                ]
            )
    save(
        "lookahead.csv",
        "source segmentation immediate delayed cuts early_bytes source_bytes".split(),
        rows,
        check,
    )
    print(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    main(a.assets, a.check)
