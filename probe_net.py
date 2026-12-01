"""Probe network reachability and locate a directly downloadable IR/VIS dataset."""
import json
import shutil
import urllib.request


def get(url, timeout=6):
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, e)


print("=== disk ===")
tot, used, free = shutil.disk_usage("D:/")
print("D: free %.1f GB of %.1f GB" % (free / 2**30, tot / 2**30))

print("")
print("=== reachability ===")
for u in ("https://api.github.com",
          "https://huggingface.co/api/models",
          "https://raw.githubusercontent.com"):
    s, b = get(u)
    print("%-42s %s" % (u, s if s else b[:90]))

print("")
print("=== HuggingFace dataset search ===")
for q in ("MSRS", "infrared+visible", "image+fusion", "TNO", "RoadScene", "M3FD"):
    s, b = get("https://huggingface.co/api/datasets?search=" + q + "&limit=10")
    if s != 200:
        print("%-16s %s" % (q, b[:110]))
        continue
    try:
        arr = json.loads(b)
    except Exception as e:
        print("%-16s parse error %s" % (q, e))
        continue
    print("%-16s %d hits: %s" % (q, len(arr), ", ".join(d.get("id", "?") for d in arr[:8])))

print("")
print("=== GitHub repo roots ===")
for repo in ("Linfeng-Tang/MSRS", "hli1221/imagefusion_densefuse",
             "LiuShuai0704/MSRS", "xingchenzhang/VIF-Benchmark"):
    s, b = get("https://api.github.com/repos/" + repo + "/contents")
    if s != 200:
        print("%-32s %s" % (repo, b[:90]))
        continue
    try:
        arr = json.loads(b)
    except Exception:
        print("%-32s parse error" % repo)
        continue
    names = [(d.get("name"), d.get("type"), d.get("size", 0)) for d in arr]
    print("%-32s %s" % (repo, ", ".join("%s%s" % (n, "/" if t == "dir" else "") for n, t, _ in names[:12])))