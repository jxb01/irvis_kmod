"""One conv slot applied T times; kernel regenerated per location each iteration.

No fused images and no no-reference metrics: the only score is a task metric
(patch classification AUC on held-out FLIR patches, closed-form ridge probe or an
end-to-end head).

Arms, chosen so the two interesting contrasts are parameter matched:

  static xT     one fixed kernel, applied T times          (iteration, no adaptation)
  static_wide   same, wider channels, matched to depth     (capacity control)
  dyn xT        kernel regenerated from the current feature each iteration
  dyn xT (more) same parameters, more iterations
  depth xT      T distinct layers                          (depth)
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
CLS = {"person": 1, "car": 2, "bicycle": 3}


def boxes_for(name):
    p = os.path.join(ANN, name + ".xml")
    if not os.path.exists(p):
        return []
    t = open(p, encoding="utf-8", errors="replace").read()
    out = []
    for m in re.finditer(r"<object>(.*?)</object>", t, re.S):
        blk = m.group(1)
        nm = re.search(r"<name>([^<]+)</name>", blk)
        bb = re.search(r"<xmin>(\d+)</xmin>\s*<ymin>(\d+)</ymin>\s*"
                       r"<xmax>(\d+)</xmax>\s*<ymax>(\d+)</ymax>", blk)
        if not bb:
            continue
        x1, y1, x2, y2 = [int(v) for v in bb.groups()]
        c = CLS.get((nm.group(1).strip().lower() if nm else ""), 0)
        out.append((x1 * SX, y1 * SY, x2 * SX, y2 * SY, c))
    return out


def overlap(box, x0, y0, s):
    x1, y1, x2, y2 = box[:4]
    ix = max(0.0, min(x2, x0 + s) - max(x1, x0))
    iy = max(0.0, min(y2, y0 + s) - max(y1, y0))
    return (ix * iy) / max((x2 - x1) * (y2 - y1), 1e-6)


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


class DynSlot(nn.Module):
    def __init__(self, C, J=4):
        super().__init__()
        self.basis = nn.ModuleList([conv(C, C) for _ in range(J)])
        self.coef = nn.Sequential(conv(C, C), nn.GELU(), nn.Conv2d(C, J, 1))
        nn.init.zeros_(self.coef[2].weight)
        nn.init.zeros_(self.coef[2].bias)

    def forward(self, h):
        c = self.coef(h)
        y = 0
        for j in range(len(self.basis)):
            y = y + c[:, j:j + 1] * self.basis[j](h)
        return h + F.gelu(y), c


class Net(nn.Module):
    def __init__(self, kind, C, T):
        super().__init__()
        self.kind, self.T = kind, T
        self.stem = conv(1, C)
        if kind == "depth":
            self.slots = nn.ModuleList([conv(C, C) for _ in range(T)])
        elif kind == "dyn":
            self.slot = DynSlot(C)
        else:
            self.slot = conv(C, C)
        self.pool = nn.AdaptiveAvgPool2d(2)
        self.head = nn.Linear(C * 4, 1)

    def forward(self, x):
        h = self.stem(x)
        drifts = []
        for t in range(self.T):
            if self.kind == "depth":
                h = h + F.gelu(self.slots[t](h))
            elif self.kind == "dyn":
                h, c = self.slot(h)
                drifts.append(c)
            else:
                h = h + F.gelu(self.slot(h))
        z = self.pool(h).flatten(1)
        return self.head(z).squeeze(1), drifts


def auc(pred, y):
    order = np.argsort(pred)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(pred) + 1)
    n1, n0 = float((y == 1).sum()), float((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


print("[data]", flush=True)
t0 = time.time()
tr_ir, tr_vs, tr_y = build(2500, 42, 0.0, 0.8)
va_ir, va_vs, va_y = build(800, 7, 0.8, 1.0)
print("  train %d  val %d  (%.0fs)" % (len(tr_y), len(va_y), time.time() - t0), flush=True)


def run(kind, C, T, steps=400, seed=0):
    torch.manual_seed(seed)
    net = Net(kind, C, T).to(DEV)
    npar = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    rng = np.random.default_rng(seed)
    net.train()
    for _ in range(steps):
        idx = rng.integers(0, len(tr_y), 32)
        a, b = tt(tr_ir, idx), tt(tr_vs, idx)
        logit, _ = net(torch.cat([a, b], 1).mean(1, keepdim=True))
        loss = F.binary_cross_entropy_with_logits(logit, torch.from_numpy(tr_y[idx]).to(DEV))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    preds, drift = [], []
    with torch.no_grad():
        for i in range(0, len(va_y), 32):
            sl = slice(i, min(i + 32, len(va_y)))
            a, b = tt(va_ir, sl), tt(va_vs, sl)
            logit, dr = net(torch.cat([a, b], 1).mean(1, keepdim=True))
            preds.append(logit.cpu().numpy())
            if dr:
                for t in range(1, len(dr)):
                    drift.append(((dr[t] - dr[t - 1]).abs().mean()
                                  / (dr[t].abs().mean() + 1e-8)).item())
    return auc(np.concatenate(preds), va_y), npar, float(np.mean(drift)) if drift else float("nan")


ARMS = [("static x1", "static", 12, 1),
        ("static x4", "static", 12, 4),
        ("static wide x4", "static", 24, 4),
        ("dyn x4", "dyn", 12, 4),
        ("dyn x8", "dyn", 12, 8),
        ("depth x4", "depth", 12, 4)]

print("", flush=True)
print("%-16s %7s %8s %8s %9s" % ("arm", "params", "AUC", "sd", "coef drift"), flush=True)
res = {}
for tag, kind, C, T in ARMS:
    t0 = time.time()
    vals = [run(kind, C, T, seed=s) for s in (0, 1, 2)]
    a = np.array([v[0] for v in vals])
    res[tag] = a
    print("%-16s %7d %8.3f %8.3f %9s   (%.0fs)"
          % (tag, vals[0][1], a.mean(), a.std(),
             "%.3f" % vals[0][2] if vals[0][2] == vals[0][2] else "  -  ",
             time.time() - t0), flush=True)