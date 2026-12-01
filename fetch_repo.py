import io, os, urllib.request, zipfile

URL = "https://codeload.github.com/ZhongyuWang-BUAA/FusionMamba/zip/refs/heads/main"
OUT = "D:/cp_dan/irvis_kmod/data_raw/FusionMamba.zip"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
req = urllib.request.Request(URL, headers={"User-Agent": "curl/8"})
with urllib.request.urlopen(req, timeout=120) as r:
    data = r.read()
print("downloaded %.1f KB" % (len(data) / 1024))
open(OUT, "wb").write(data)

z = zipfile.ZipFile(io.BytesIO(data))
names = z.namelist()
print("entries:", len(names))
files = [n for n in names if not n.endswith("/")]
for n in files[:40]:
    print("  %-64s %7.1f KB" % (n, z.getinfo(n).file_size / 1024))

for cand in ("README.md", "requirements.txt", "environment.yml"):
    hit = [n for n in files if n.endswith("/" + cand) or n == cand]
    if hit:
        txt = z.read(hit[0]).decode("utf-8", "replace")
        print("")
        print("=== %s ===" % hit[0])
        print(txt[:2500])