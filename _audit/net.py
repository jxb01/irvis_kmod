import urllib.request, sys
UA = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) curl/8'}
URLS = [
    'https://codeload.github.com/hanna-xu/RoadScene/zip/refs/heads/main',
    'https://codeload.github.com/hanna-xu/RoadScene/zip/refs/heads/master',
    'https://codeload.github.com/Linfeng-Tang/MSRS/zip/refs/heads/main',
    'https://raw.githubusercontent.com/hanna-xu/RoadScene/main/README.md',
    'https://gitee.com/',
    'https://hf-mirror.com/',
]
for u in URLS:
    try:
        req = urllib.request.Request(u, method='HEAD', headers=UA)
        with urllib.request.urlopen(req, timeout=12) as r:
            print('OK  %-6s %12s  %s' % (r.status, r.headers.get('Content-Length'), u))
    except Exception as e:
        print('ERR %-40s %s' % (type(e).__name__, u))