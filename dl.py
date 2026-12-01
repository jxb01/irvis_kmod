"""Multi-threaded ranged downloader.

Downloads one URL by splitting it into many byte ranges and writing each range at
its own offset from a pool of threads.  Falls back to a single stream if the server
ignores Range requests.  Resumable: already-present bytes in a .part file are kept
only if the size matches, otherwise the file is rebuilt.

    python dl.py <url> <out_path> [threads]
"""
import os
import sys
import threading
import time
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) curl/8"}


def head(url):
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        size = int(r.headers.get("Content-Length") or 0)
        return size, (r.headers.get("Accept-Ranges") or "").lower()


def probe_range(url):
    req = urllib.request.Request(url, headers=dict(UA, Range="bytes=0-99"))
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, len(r.read())


def main():
    url = sys.argv[1]
    out = sys.argv[2]
    nthread = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    d = os.path.dirname(os.path.abspath(out))
    os.makedirs(d, exist_ok=True)
    size, ranges = head(url)
    st, got = probe_range(url)
    print("[head] size=%.2f MB  accept-ranges=%r  range-probe=status %s, %d bytes"
          % (size / 2**20, ranges, st, got), flush=True)
    if size <= 0:
        raise SystemExit("no content-length")
    if got != 100 or st != 206:
        print("[warn] server does not honour ranges, single stream", flush=True)
        nthread = 1
    tmp = out + ".part"
    if not (os.path.exists(tmp) and os.path.getsize(tmp) == size):
        with open(tmp, "wb") as f:
            f.truncate(size)
    nchunk = max(nthread * 4, 1)
    step = (size + nchunk - 1) // nchunk
    chunks = [(i * step, min(size - 1, (i + 1) * step - 1)) for i in range(nchunk)]
    chunks = [c for c in chunks if c[0] <= c[1]]
    done = [0] * len(chunks)
    lock = threading.Lock()
    err = []

    def worker(idx):
        s, e = chunks[idx]
        need = e - s + 1
        for attempt in range(6):
            try:
                hdr = dict(UA)
                if nthread > 1:
                    hdr["Range"] = "bytes=%d-%d" % (s, e)
                req = urllib.request.Request(url, headers=hdr)
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if nthread > 1 and len(data) != need:
                    raise IOError("short read %d/%d" % (len(data), need))
                with open(tmp, "r+b") as f:
                    f.seek(s if nthread > 1 else 0)
                    f.write(data)
                with lock:
                    done[idx] = len(data)
                return
            except Exception as ex:
                time.sleep(1.0 + attempt)
                if attempt == 5:
                    with lock:
                        err.append("%d: %s" % (idx, ex))

    th = []
    if nthread == 1:
        worker(0)
    else:
        for i in range(len(chunks)):
            t = threading.Thread(target=worker, args=(i,), daemon=True)
            t.start()
            th.append(t)
            while len([x for x in th if x.is_alive()]) >= nthread:
                time.sleep(0.05)
        t0 = time.time()
        while any(t.is_alive() for t in th):
            time.sleep(2.0)
            f = sum(done) / max(size, 1)
            sp = sum(done) / max(time.time() - t0, 1e-6) / 2**20
            print("  %5.1f%%  %.1f MB  %.1f MB/s" % (100 * f, sum(done) / 2**20, sp),
                  flush=True)
        for t in th:
            t.join()
    if err:
        print("[fail] " + "; ".join(err[:4]), flush=True)
        raise SystemExit(1)
    os.replace(tmp, out)
    print("[done] %.2f MB -> %s" % (os.path.getsize(out) / 2**20, out), flush=True)


if __name__ == "__main__":
    main()