import os, zipfile
import numpy as np
from PIL import Image

SRC = "D:/cp_dan/irvis_kmod/data_raw/flir_aligned.zip"
DST = "D:/cp_dan/irvis_kmod/data_raw/flir"
z = zipfile.ZipFile(SRC)
want = [n for n in z.namelist() if n.startswith("align/Annotations/") and not n.endswith("/")]
print("annotation entries:", len(want))
print("examples:", want[:4])
for n in want:
    z.extract(n, DST)
print("extracted")

d = os.path.join(DST, "align", "Annotations")
fs = sorted(os.listdir(d))
xmls = [f for f in fs if f.endswith(".xml")]
masks = [f for f in fs if f.endswith(".jpg")]
print("xml:", len(xmls), " mask jpg:", len(masks))

x = os.path.join(d, xmls[0])
txt = open(x, encoding="utf-8", errors="replace").read()
print("")
print("--- first xml (first 900 chars) ---")
print(txt[:900])

m = np.asarray(Image.open(os.path.join(d, masks[0])).convert("L"))
print("")
print("mask:", masks[0], m.shape, "unique values:", np.unique(m)[:8], "positive frac %.3f" % (m > 127).mean())