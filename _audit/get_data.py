import os, sys, time, urllib.request, zipfile
UA = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) curl/8'}


def fetch(url, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out) and os.path.getsize(out) > 0:
        print('[skip] exists %s (%.1f MB)' % (out, os.path.getsize(out) / 2**20), flush=True)
        return out
    tmp = out + '.part'
    t0 = time.time()
    n = 0
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, 'wb') as f:
        total = int(r.headers.get('Content-Length') or 0)
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b); n += len(b)
            if n % (32 << 20) < (1 << 20):
                print('  %.1f MB %s  %.1f MB/s' % (n / 2**20, ('/%.1f' % (total / 2**20)) if total else '',
                                                   n / 2**20 / max(time.time() - t0, 1e-6)), flush=True)
    os.replace(tmp, out)
    print('[done] %.1f MB -> %s  %.0fs' % (n / 2**20, out, time.time() - t0), flush=True)
    return out


def peek(path, n=12):
    z = zipfile.ZipFile(path)
    names = z.namelist()
    print('  entries: %d' % len(names))
    for nm in names[:n]:
        print('    %-70s %8.1f KB' % (nm, z.getinfo(nm).file_size / 1024))
    return names


if __name__ == '__main__':
    url, out = sys.argv[1], sys.argv[2]
    fetch(url, out)
    peek(out)