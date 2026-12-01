import re, zipfile

z = zipfile.ZipFile("D:/cp_dan/irvis_kmod/data_raw/FusionMamba.zip")
for f in ("FusionMamba-main/models/vmamba_Fusion_efficross.py", "FusionMamba-main/models/cross.py"):
    try:
        t = z.read(f).decode("utf-8", "replace")
    except KeyError:
        continue
    print("=== %s ===" % f)
    for kw in ("sobel", "Sobel", "laplac", "edge", "grad", "avg_pool", "diff", "highpass", "conv2d"):
        n = len(re.findall(kw, t))
        if n:
            print("  %-10s x%d" % (kw, n))
    # show the lines around the first sobel mention
    for m in list(re.finditer("sobel", t, re.I))[:2]:
        s = max(0, m.start() - 350)
        print("  ...", t[s:m.start() + 450].replace(chr(10), " ")[:700], "...")
    print("")