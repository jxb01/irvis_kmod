import io, re, zipfile

z = zipfile.ZipFile("D:/cp_dan/irvis_kmod/data_raw/FusionMamba.zip")
names = z.namelist()

def dump(name, out, limit=6000):
    txt = z.read(name).decode("utf-8", "replace")
    with open(out, "w", encoding="utf-8") as f:
        f.write(txt[:limit])
    return txt

r = dump("FusionMamba-main/README.md", "D:/cp_dan/irvis_kmod/data_raw/README_fusionmamba.txt")
print("README chars:", len(r))

# look for the scanning direction and the CUDA dependency in the model and README
model = z.read("FusionMamba-main/models/vmamba_Fusion_efficross.py").decode("utf-8", "replace")
for kw in ("reverse", "forward", "bidirection", "SelectiveScan", "flops", "CrossScan", "VSSM"):
    n = len(re.findall(kw, model, re.I))
    print("model contains %-14s x%d" % (kw, n))

readme_l = r.lower()
for kw in ("cuda", "compile", "pip install", "mamba_ssm", "causal", "weight", "pretrain"):
    print("README mentions %-12s %s" % (kw, kw in readme_l))