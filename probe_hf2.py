"""Inspect candidate HF datasets: file tree, sizes, structure."""
import json
import urllib.request

BASE = "https://hf-mirror.com"


def get(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, e)


CANDS = ["Frencis/M3FD_RGBT", "jay-jnp/m3fd_fusion", "lpy-china/Infrared_visible",
         "jsonhash/FLIR_aligned", "iamzihan/ImageFusionCollection"]

for cid in CANDS:
    s, b = get(BASE + "/api/datasets/" + cid + "/tree/main?recursive=true")
    if s != 200:
        print("%-30s %s" % (cid, b[:110]))
        print("")
        continue
    try:
        arr = json.loads(b)
    except Exception as e:
        print("%-30s parse %s" % (cid, e))
        print("")
        continue
    files = [x for x in arr if x.get("type") == "file"]
    total = sum(x.get("size", 0) or 0 for x in files)
    exts = {}
    for x in files:
        e = x["path"].rsplit(".", 1)[-1].lower() if "." in x["path"] else "?"
        exts[e] = exts.get(e, 0) + 1
    print("%-30s files=%d  total=%.2f GB  exts=%s"
          % (cid, len(files), total / 2**30, dict(sorted(exts.items(), key=lambda t: -t[1])[:5])))
    for x in files[:6]:
        print("      %-58s %8.2f MB" % (x["path"], (x.get("size") or 0) / 2**20))
    dirs = sorted({x["path"].rsplit("/", 1)[0] for x in files if "/" in x["path"]})
    print("      dirs: %s" % ", ".join(dirs[:8]))
    print("")