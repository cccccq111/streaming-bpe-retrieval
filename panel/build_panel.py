"""Construct a public benchmark from pinned archives and deterministic stress strings."""

from pathlib import Path
from zipfile import ZipFile
import csv, io, hashlib, json, urllib.request, argparse

HERE = Path(__file__).resolve().parent
SOURCES = {
    "cpython": ("python/cpython", "v3.12.5", "ff3bc82f7c9882c27aad597aac79355da7257186"),
    "go": ("golang/go", "go1.23.0", "6885bad7dd86880be6929c02085e5c7a67ff2887"),
    "tldr2": ("tldr-pages/tldr", "v2.3", "3b17800dbd75c5e19287e2f955c5886c446d2ec3"),
}
LANG = ("zh", "hi", "ru", "ko", "ja", "fr", "es", "ta")


def digest(b):
    return hashlib.sha256(b).hexdigest()


def need(ok, why):
    if not ok:
        raise ValueError(why)


def archive(name, folder):
    project, tag, commit = SOURCES[name]
    if folder:
        file = folder / (name + ".zip")
    else:
        uri = f"https://codeload.github.com/{project}/zip/refs/tags/{tag}"
        print("Fetching", uri, flush=True)
        with urllib.request.urlopen(uri, timeout=180) as r:
            file = io.BytesIO(r.read())
    z = ZipFile(file)
    if z.comment:
        need(z.comment.decode() == commit, "Unexpected archive revision for " + name)
    return z


def stress():
    for j in range(1, 24):
        for k, t in enumerate(
            (
                "x" * (19 * j + 7),
                ("\r\n \t\n" * j) + "\r",
                ("!\n#\r\n" * j) + "@",
                "a" + ("\u0315\u031a" * j) + "\u0300",
                ("中文かな한글" * j) + "。",
                ("a\t0\vX\f" * j) + "b",
                " ".join(["red", "blue"] * j + ["end"]),
                ("9\n7\r\n" * j) + "1",
                ("👩\u200d💻\u00a0é" * j) + "!",
                ("end. \nnext!\t0 " * j) + "ok",
            ),
            1,
        ):
            yield f"family-{k:02}/scale-{j:02}", t


def build(folder):
    target = []
    mapping = []
    seen = set()

    def add(group, project, path, t):
        raw = t.encode()
        h = digest(raw)
        need(h not in seen, "Repeated file")
        seen.add(h)
        mapping.append([len(target), group, project, path, len(raw), h])
        target.append(dict(domain=group, text=t))

    for key in SOURCES:
        with archive(key, folder) as z:
            members = {
                f.filename.split("/", 1)[1]: f
                for f in z.infolist()
                if not f.is_dir() and "/" in f.filename
            }
            for lang in LANG if key == "tldr2" else ("",):
                if key == "cpython":
                    pref, ext, lo, hi, count = "Lib/", ".py", 1024, 16384, 384
                elif key == "go":
                    pref, ext, lo, hi, count = "src/", ".go", 1024, 16384, 384
                else:
                    pref, ext, lo, hi, count = "pages." + lang + "/common/", ".md", 128, 8192, 40
                choices = [
                    p
                    for p, f in members.items()
                    if p.startswith(pref)
                    and p.endswith(ext)
                    and lo <= f.file_size <= hi
                    and "/vendor/" not in p
                    and "/testdata/" not in p
                ]
                choices.sort(
                    key=lambda path: digest(("pair-study-v1/" + key + "/" + path).encode())
                )
                n = 0
                for path in choices:
                    data = z.read(members[path])
                    if digest(data) in seen or b"\0" in data:
                        continue
                    try:
                        text = data.decode("utf-8")
                    except UnicodeDecodeError:
                        continue
                    add("multi" if lang else "code", key, path, text)
                    n += 1
                    if n == count:
                        break
                need(n == count, "Too few texts " + key + lang)
    for name, t in stress():
        add("stress", "generator", name, t)
    need(len(target) == 1318, "Panel size")
    b = io.StringIO()
    w = csv.writer(b, lineterminator="\n")
    w.writerow(["index", "group", "source", "relative_path", "utf8_bytes", "sha256"])
    w.writerows(mapping)
    return json.dumps(target, separators=(",", ":"), ensure_ascii=True).encode(), b.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--source-dir", type=Path, help="Directory with cpython.zip, go.zip and tldr2.zip"
    )
    g.add_argument("--download", action="store_true")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    payload, mapping = build(a.source_dir)
    need(mapping == (HERE / "manifest.csv").read_text("utf-8"), "Source paths or file bytes differ")
    need(
        digest(payload) == "661711d34f2b0f9b6d46ce824764174926cdf1e5827f54a39d93f93fe2c3a465",
        "Panel digest mismatch",
    )
    a.out.mkdir(exist_ok=True, parents=True)
    out = a.out / "panel.json"
    need(
        not out.exists() or out.read_bytes() == payload,
        "Different panel.json already exists. Choose a fresh directory.",
    )
    if not out.exists():
        out.write_bytes(payload)
    print("Verified", len(mapping.splitlines()) - 1, "records", digest(payload))
