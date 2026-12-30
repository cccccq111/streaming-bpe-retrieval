"""Extract sums of cut offsets by distance from the end, for Fig. 3."""

from pathlib import Path
import sys, csv, io
from collections import Counter
from resegment import HERE, ref, sample


def run(assets, check):
    docs = list(sample(assets))
    sums = Counter()
    for name in ref.NAMES:
        src = ref.tokenizer(assets, name)
        table = ref.byte_table(src)
        rule = ref.Probe(src, table, src)
        for _, text in docs:
            ids = src.encode(text, add_special_tokens=False).ids
            offset = 0
            cuts = []
            for j, tok in enumerate(ids):
                if j and rule.left[ids[j - 1]] and rule.right[tok]:
                    cuts.append(offset)
                offset += len(table[tok])
            for k, value in enumerate(reversed(cuts)):
                sums[k] += 2 * value
    with (HERE / "summary.csv").open(encoding="utf8") as f:
        assert sums[0] == int(next(csv.DictReader(f))["early_bytes"])
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["distance_from_last", "sum_byte_offsets"])
    w.writerows(sorted(sums.items()))
    dest = HERE / "offsets.csv"
    if check:
        assert dest.read_text(encoding="utf8") == f.getvalue()
    else:
        dest.write_bytes(f.getvalue().encode())


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--check" in sys.argv)
