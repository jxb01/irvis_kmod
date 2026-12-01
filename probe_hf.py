"""Search the HuggingFace mirror for IR/VIS fusion datasets."""
import json
import urllib.request

BASE = "https://hf-mirror.com"


def get(url, timeout=10):
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, e)


s, b = get(BASE + "/api/datasets?limit=3")
print("api datasets:", s, "" if s == 200 else b[:120])

for q in ("MSRS", "TNO", "RoadScene", "M3FD", "infrared", "image-fusion",
          "visible", "multi-spectral", "FLIR"):
    s, b = get(BASE + "/api/datasets?search=" + q + "&limit=12")
    if s != 200:
        print("%-16s %s" % (q, b[:100]))
        continue
    try:
        arr = json.loads(b)
    except Exception as e:
        print("%-16s parse %s" % (q, e))
        continue
    print("%-16s %2d: %s" % (q, len(arr), " | ".join(d.get("id", "?") for d in arr[:12])))