"""Which download hosts are actually reachable from here?"""
import urllib.request

HOSTS = [
    ("github.com", "https://github.com"),
    ("codeload.github.com", "https://codeload.github.com"),
    ("objects.githubusercontent.com", "https://objects.githubusercontent.com"),
    ("hf-mirror.com", "https://hf-mirror.com"),
    ("huggingface.co", "https://huggingface.co"),
    ("gitee.com", "https://gitee.com"),
    ("modelscope.cn", "https://www.modelscope.cn"),
    ("ghproxy.net", "https://ghproxy.net"),
    ("gh-proxy.com", "https://gh-proxy.com"),
    ("raw.gitmirror.com", "https://raw.gitmirror.com"),
    ("cdn.jsdelivr.net", "https://cdn.jsdelivr.net"),
    ("pypi.org", "https://pypi.org"),
]


def probe(url, timeout=6):
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status
    except Exception as e:
        return "%s" % type(e).__name__


for name, u in HOSTS:
    print("%-32s %s" % (name, probe(u)))