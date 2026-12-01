import collections
import os
import zipfile

SRC = "D:/cp_dan/irvis_kmod/data_raw/flir_aligned.zip"
DST = "D:/cp_dan/irvis_kmod/data_raw/flir"
z = zipfile.ZipFile(SRC)

names = [i.filename for i in z.infolist()]
jp = [n for n in names if n.startswith("align/JPEGImages/") and not n.endswith("/")]
print("JPEGImages entries:", len(jp))
tag = collections.Counter(n.rsplit("/", 1)[-1].split("_")[-1] for n in jp)
print("suffixes:", dict(tag.most_common(8)))

os.makedirs(DST, exist_ok=True)
want = [n for n in names if n.startswith("align/JPEGImages/") or n.endswith(".txt")]
print("extracting %d entries" % len(want))
for k, n in enumerate(want):
    z.extract(n, DST)
    if k % 2000 == 0:
        print("  %d/%d" % (k, len(want)), flush=True)
print("done")

base = os.path.join(DST, "align", "JPEGImages")
fs = sorted(os.listdir(base))
print("files:", len(fs))
print("first 6:", fs[:6])
for t in ("align_train.txt", "align_validation.txt"):
    pth = os.path.join(DST, "align", t)
    with open(pth, encoding="utf-8", errors="replace") as f:
        lines = [l.strip() for l in f if l.strip()]
    print("%s: %d lines, first: %s" % (t, len(lines), lines[0] if lines else ""))