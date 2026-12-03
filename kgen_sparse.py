"""Apply the conv only at a subset of locations each iteration.

    h_{t+1} = h_t + m(p) * act(conv(h_t))        m in {0,1} or [0,1]

This is a per-location gate on the residual, so it decides WHERE to refine rather
than WHAT to compute.  Measured on a task metric (patch classification AUC), not on
fused images.

Note on cost: on dense GPU kernels the masked-out positions are still computed.  No
FLOPs are saved unless a sparse kernel is used; what is tested here is whether the
function improves.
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
        if not bb:
            continue
        x1, y1, x2, y2 = [int(v) for v in bb.groups()]
        out.append((x1 * SX, y1 * SY, x2 * SX, y2 * SY))
    return out


def overlap(b, x0, y0, s):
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
            if max(overlap(bb, x0, y0, PS) for bb in bx) > 0.6:
                pos.append((k, y0, x0))
                break
    for k in rng.permutation(sel):
        if len(neg) >= n_each:
            break
        bx = allb[k]
        for _ in range(10):
            x0 = int(rng.integers(0, W0 - PS + 1))
            y0 = int(rng.integers(0, H0 - PS + 1))
            if not bx or max(overlap(bb, x0, y0, PS) for bb in bx) == 0.0:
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


class Net(nn.Module):
    def __init__(self, mode, C=12, T=4, keep=0.5):
        super().__init__()
        self.mode, self.T, self.keep = mode, T, keep
        self.stem = conv(1, C)
        self.slot = conv(C, C)
        if mode in ("soft", "hard"):
            self.gate = nn.Sequential(conv(C, C), nn.GELU(), nn.Conv2d(C, 1, 1))
        self.pool = nn.AdaptiveAvgPool2d(2)
        self.head = nn.Linear(C * 4, 1)

    def forward(self, x):
        h = self.stem(x)
        frac = []
        for _ in range(self.T):
            y = F.gelu(self.slot(h))
            if self.mode == "dense":
                h = h + y
            elif self.mode == "soft":
                m = torch.sigmoid(self.gate(h))
                h = h + m * y
                frac.append(float(m.mean()))
            elif self.mode == "hard":
                logit = self.gate(h)
                hard = (logit > 0).float()
                m = hard + torch.sigmoid(logit) - torch.sigmoid(logit).detach()
                h = h + m * y
                frac.append(float(hard.mean()))
            else:  # grad: training-free, refine only where the feature is busy
                g = (h * h).mean(1, keepdim=True)
                thr = g.flatten(1).quantile(self.keep, dim=1).view(-1, 1, 1, 1)
                m = (g > thr).float()
                h = h + m * y
                frac.append(float(m.mean()))
        z = self.pool(h).flatten(1)
        return self.head(z).squeeze(1), (float(np.mean(frac)) if frac else float("nan"))


def auc(p, y):
    o = np.argsort(p)
    r = np.empty_like(o, dtype=np.float64)
    r[o] = np.arange(1, len(p) + 1)
    n1, n0 = float((y == 1).sum()), float((y == 0).sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


print("[data]", flush=True)
tr_ir, tr_vs, tr_y = build(2500, 42, 0.0, 0.8)
va_ir, va_vs, va_y = build(800, 7, 0.8, 1.0)
print("  train %d  val %d" % (len(tr_y), len(va_y)), flush=True)


def run(mode, seed, steps=400):
    torch.manual_seed(seed)
    net = Net(mode).to(DEV)
    npar = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    rng = np.random.default_rng(seed)
    net.train()
    for _ in range(steps):
        idx = rng.integers(0, len(tr_y), 32)
        x = 0.5 * (tt(tr_ir, idx) + tt(tr_vs, idx))
        logit, _ = net(x)
        loss = F.binary_cross_entropy_with_logits(logit, torch.from_numpy(tr_y[idx]).to(DEV))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    preds, fr = [], []
    with torch.no_grad():
        for i in range(0, len(va_y), 32):
            sl = slice(i, min(i + 32, len(va_y)))
            x = 0.5 * (tt(va_ir, sl) + tt(va_vs, sl))
            logit, f = net(x)
            preds.append(logit.cpu().numpy())
            fr.append(f)
    return auc(np.concatenate(preds), va_y), npar, float(np.mean(fr))


print("", flush=True)
print("%-14s %7s %8s %8s %10s" % ("arm", "params", "AUC", "sd", "kept frac"), flush=True)
for mode, tag in (("dense", "dense (all pts)"), ("soft", "soft gate"),
                  ("hard", "hard gate"), ("grad", "grad-selected")):
    t0 = time.time()
    vals = [run(mode, s) for s in (0, 1, 2)]
    a = np.array([v[0] for v in vals])
    print("%-14s %7d %8.3f %8.3f %10s   (%.0fs)"
          % (tag, vals[0][1], a.mean(), a.std(),
             "%.2f" % vals[0][2] if vals[0][2] == vals[0][2] else "  -  ",
             time.time() - t0), flush=True)