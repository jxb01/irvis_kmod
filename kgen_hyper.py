"""Is the hypernetwork (coefficient net) simply too small?

Sweep its width / basis count, and measure the SPATIAL variation of the generated
coefficients.  If the coefficient field is nearly constant, the dynamic slot has
degenerated to a static conv and "too small" is the right diagnosis.  If it varies a
lot and still loses, capacity is not the problem.
"""
import os
import re
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.cuda.set_per_process_memory_fraction(0.45, 0)

CACHE = "D:/cp_dan/irvis_kmod/data_cache"
ANN = "D:/cp_dan/irvis_kmod/data_raw/flir/align/Annotations"
SPLIT = "D:/cp_dan/irvis_kmod/data_raw/flir/align"
PS, H0, W0 = 128, 256, 320
SX, SY = W0 / 640.0, H0 / 512.0


def boxes_for(name):
    p = os.path.join(ANN, name + ".xml")
    if not os.path.exists(p):
        return []
    t = open(p, encoding="utf-8", errors="replace").read()
    out = []
    for m in re.finditer(r"<object>(.*?)</object>", t, re.S):
        bb = re.search(r"<xmin>(\d+)</xmin>\s*<ymin>(\d+)</ymin>\s*"
                       r"<xmax>(\d+)</xmax>\s*<ymax>(\d+)</ymax>", m.group(1))
        if bb:
            x1, y1, x2, y2 = [int(v) for v in bb.groups()]
            out.append((x1 * SX, y1 * SY, x2 * SX, y2 * SY))
    return out


def ov(b, x0, y0, s):
    ix = max(0.0, min(b[2], x0 + s) - max(b[0], x0))
    iy = max(0.0, min(b[3], y0 + s) - max(b[1], y0))
    return (ix * iy) / max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)


def build(n_each, seed, lo, hi):
    ir = np.load(os.path.join(CACHE, "train_ir.npy"), mmap_mode="r")
    vs = np.load(os.path.join(CACHE, "train_vs.npy"), mmap_mode="r")
    names = [l.strip() for l in open(os.path.join(SPLIT, "align_train.txt"),
                                    encoding="utf-8", errors="replace") if l.strip()]
    sel = np.arange(int(len(names) * lo), int(len(names) * hi))
    allb = {i: boxes_for(names[i]) for i in sel}
    rng = np.random.default_rng(seed)
    pos, neg = [], []
    for k in rng.permutation(sel):
        if len(pos) >= n_each:
            break
        bx = allb[k]
        if not bx:
            continue
        for _ in range(8):
            b = bx[int(rng.integers(len(bx)))]
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            x0 = int(np.clip(cx - PS / 2 + rng.integers(-8, 9), 0, W0 - PS))
            y0 = int(np.clip(cy - PS / 2 + rng.integers(-8, 9), 0, H0 - PS))
            if max(ov(bb, x0, y0, PS) for bb in bx) > 0.6:
                pos.append((k, y0, x0))
                break
    for k in rng.permutation(sel):
        if len(neg) >= n_each:
            break
        bx = allb[k]
        for _ in range(10):
            x0 = int(rng.integers(0, W0 - PS + 1))
            y0 = int(rng.integers(0, H0 - PS + 1))
            if not bx or max(ov(bb, x0, y0, PS) for bb in bx) == 0.0:
                neg.append((k, y0, x0))
                break
    n = min(len(pos), len(neg))
    picks = pos[:n] + neg[:n]
    y = np.array([1.0] * n + [0.0] * n, np.float32)
    ai = np.stack([ir[k, a:a + PS, b:b + PS] for k, a, b in picks]).astype(np.uint8)
    av = np.stack([vs[k, a:a + PS, b:b + PS] for k, a, b in picks]).astype(np.uint8)
    return ai, av, y


def tt(a, idx):
    return torch.from_numpy(a[idx].astype(np.float32) / 255.0).unsqueeze(1).to(DEV)


def conv(ci, co, k=3):
    return nn.Conv2d(ci, co, k, padding=k // 2)


class DynSlot(nn.Module):
    def __init__(self, C, J, W):
        super().__init__()
        self.basis = nn.ModuleList([conv(C, C) for _ in range(J)])
        self.coef = nn.Sequential(conv(C, W), nn.GELU(), conv(W, W), nn.GELU(),
                                  nn.Conv2d(W, J, 1))
        nn.init.zeros_(self.coef[-1].weight)
        nn.init.zeros_(self.coef[-1].bias)

    def forward(self, h):
        c = self.coef(h)
        y = 0
        for j in range(len(self.basis)):
            y = y + c[:, j:j + 1] * self.basis[j](h)
        return h + F.gelu(y), c


class Net(nn.Module):
    def __init__(self, kind, C, T, J=4, W=12):
        super().__init__()
        self.kind, self.T = kind, T
        self.stem = conv(1, C)
        if kind == "dyn":
            self.slot = DynSlot(C, J, W)
        else:
            self.slot = conv(C, C)
        self.pool = nn.AdaptiveAvgPool2d(2)
        self.head = nn.Linear(C * 4, 1)

    def forward(self, x):
        h = self.stem(x)
        cs = []
        for _ in range(self.T):
            if self.kind == "dyn":
                h, c = self.slot(h)
                cs.append(c)
            else:
                h = h + F.gelu(self.slot(h))
        return self.head(self.pool(h).flatten(1)).squeeze(1), cs


def auc(p, y):
    o = np.argsort(p)
    r = np.empty_like(o, dtype=np.float64)
    r[o] = np.arange(1, len(p) + 1)
    n1, n0 = float((y == 1).sum()), float((y == 0).sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


print("[data]", flush=True)
tr_ir, tr_vs, tr_y = build(2500, 42, 0.0, 0.8)
va_ir, va_vs, va_y = build(800, 7, 0.8, 1.0)
print("  train %d val %d" % (len(tr_y), len(va_y)), flush=True)


def run(kind, C, T, J, W, seed, steps=300):
    torch.manual_seed(seed)
    net = Net(kind, C, T, J, W).to(DEV)
    npar = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    rng = np.random.default_rng(seed)
    net.train()
    for _ in range(steps):
        i = rng.integers(0, len(tr_y), 24)
        x = 0.5 * (tt(tr_ir, i) + tt(tr_vs, i))
        logit, _ = net(x)
        loss = F.binary_cross_entropy_with_logits(logit, torch.from_numpy(tr_y[i]).to(DEV))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    preds, spatial = [], []
    with torch.no_grad():
        for i in range(0, len(va_y), 24):
            sl = slice(i, min(i + 24, len(va_y)))
            x = 0.5 * (tt(va_ir, sl) + tt(va_vs, sl))
            logit, cs = net(x)
            preds.append(logit.cpu().numpy())
            if cs:
                c = cs[-1]
                spatial.append(float((c.std(dim=(2, 3)).mean())
                                     / (c.abs().mean() + 1e-8)))
    return (auc(np.concatenate(preds), va_y), npar,
            float(np.mean(spatial)) if spatial else float("nan"))


print("", flush=True)
print("%-24s %7s %8s %10s" % ("arm", "params", "AUC", "coef spatial sd"), flush=True)
ARMS = [("static x4", "static", 12, 4, 4, 12),
        ("dyn J4 W12 (original)", "dyn", 12, 4, 4, 12),
        ("dyn J4 W32", "dyn", 12, 4, 4, 32),
        ("dyn J8 W32", "dyn", 12, 4, 8, 32),
        ("dyn J8 W64", "dyn", 12, 4, 8, 64)]
for tag, kind, C, T, J, W in ARMS:
    t0 = time.time()
    v = run(kind, C, T, J, W, 0)
    print("%-24s %7d %8.3f %10s   (%.0fs)"
          % (tag, v[1], v[0], "%.3f" % v[2] if v[2] == v[2] else "  -  ",
             time.time() - t0), flush=True)