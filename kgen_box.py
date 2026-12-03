"""Box output where the object can be ANYWHERE in the patch.

The previous runs cropped patches centred on the object, so the box was always near
(0.5, 0.5) and localisation was trivial by construction.  Here patches are cut on a
random grid position, keeping only crops that fully contain one box.  Now "where is
it" is a real question, so a spatially varying kernel finally has something to do.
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


def build(n_target, seed, lo, hi):
    ir = np.load(os.path.join(CACHE, "train_ir.npy"), mmap_mode="r")
    vs = np.load(os.path.join(CACHE, "train_vs.npy"), mmap_mode="r")
    names = [l.strip() for l in open(os.path.join(SPLIT, "align_train.txt"),
                                    encoding="utf-8", errors="replace") if l.strip()]
    sel = np.arange(int(len(names) * lo), int(len(names) * hi))
    allb = {i: boxes_for(names[i]) for i in sel}
    rng = np.random.default_rng(seed)
    picks = []
    for k in rng.permutation(sel):
        if len(picks) >= n_target:
            break
        bx = allb[k]
        if not bx:
            continue
        for _ in range(12):
            b = bx[int(rng.integers(len(bx)))]
            bw, bh = b[2] - b[0], b[3] - b[1]
            if bw < 10 or bh < 10:
                continue
            # random crop that fully contains this box
            lo_x = max(0, int(b[2] - PS))
            hi_x = min(int(b[0]), W0 - PS)
            lo_y = max(0, int(b[3] - PS))
            hi_y = min(int(b[1]), H0 - PS)
            if hi_x < lo_x or hi_y < lo_y:
                continue
            x0 = int(rng.integers(lo_x, hi_x + 1))
            y0 = int(rng.integers(lo_y, hi_y + 1))
            x1, y1, x2, y2 = b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0
            if x1 < 1 or y1 < 1 or x2 > PS - 1 or y2 > PS - 1:
                continue
            picks.append((k, y0, x0, (x1 + x2) / 2 / PS, (y1 + y2) / 2 / PS,
                          (x2 - x1) / PS, (y2 - y1) / PS))
            break
    box = np.array([p[3:] for p in picks], np.float32)
    ai = np.stack([ir[k, a:a + PS, b:b + PS] for k, a, b, *_ in picks]).astype(np.uint8)
    av = np.stack([vs[k, a:a + PS, b:b + PS] for k, a, b, *_ in picks]).astype(np.uint8)
    return ai, av, box


def tt(a, idx):
    return torch.from_numpy(a[idx].astype(np.float32) / 255.0).unsqueeze(1).to(DEV)


def conv(ci, co, k=3):
    return nn.Conv2d(ci, co, k, padding=k // 2)


class DynSlot(nn.Module):
    def __init__(self, C, J, W):
        super().__init__()
        self.basis = nn.ModuleList([conv(C, C) for _ in range(J)])
        self.coef = nn.Sequential(conv(C, W), nn.GELU(), nn.Conv2d(W, J, 1))
        nn.init.zeros_(self.coef[-1].weight)
        nn.init.zeros_(self.coef[-1].bias)

    def forward(self, h):
        c = self.coef(h)
        y = 0
        for j in range(len(self.basis)):
            y = y + c[:, j:j + 1] * self.basis[j](h)
        return h + F.gelu(y), c


class Net(nn.Module):
    def __init__(self, kind, T, J=4, W=12, C=16):
        super().__init__()
        self.kind, self.T = kind, T
        self.stem = conv(2, C)
        if kind == "dyn":
            self.slot = DynSlot(C, J, W)
        elif kind == "depth":
            self.slots = nn.ModuleList([conv(C, C) for _ in range(T)])
        else:
            self.slot = conv(C, C)
        self.hm = nn.Conv2d(C, 1, 1)
        self.wh = nn.Linear(C, 2)

    def forward(self, x):
        h = self.stem(x)
        for t in range(self.T):
            if self.kind == "dyn":
                h, _ = self.slot(h)
            elif self.kind == "depth":
                h = h + F.gelu(self.slots[t](h))
            else:
                h = h + F.gelu(self.slot(h))
        B, Cc, Hh, Ww = h.shape
        p = torch.softmax(self.hm(h).view(B, -1), -1).view(B, 1, Hh, Ww)
        ys = (torch.arange(Hh, device=h.device, dtype=h.dtype) + 0.5) / Hh
        xs = (torch.arange(Ww, device=h.device, dtype=h.dtype) + 0.5) / Ww
        cy = (p.sum(3) * ys.view(1, 1, -1)).sum(2).squeeze(1)
        cx = (p.sum(2) * xs.view(1, 1, -1)).sum(2).squeeze(1)
        wh = torch.sigmoid(self.wh(h.mean(dim=(2, 3))))
        return torch.stack([cx, cy, wh[:, 0], wh[:, 1]], 1)


def iou(p, g):
    p, g = p * PS, g * PS
    px1, py1 = p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2
    px2, py2 = p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2
    gx1, gy1 = g[:, 0] - g[:, 2] / 2, g[:, 1] - g[:, 3] / 2
    gx2, gy2 = g[:, 0] + g[:, 2] / 2, g[:, 1] + g[:, 3] / 2
    ix = np.clip(np.minimum(px2, gx2) - np.maximum(px1, gx1), 0, None)
    iy = np.clip(np.minimum(py2, gy2) - np.maximum(py1, gy1), 0, None)
    inter = ix * iy
    return inter / (p[:, 2] * p[:, 3] + g[:, 2] * g[:, 3] - inter + 1e-8)


print("[data]", flush=True)
tr_ir, tr_vs, tr_b = build(2000, 42, 0.0, 0.8)
va_ir, va_vs, va_b = build(600, 7, 0.8, 1.0)
mu = tr_b.mean(0)
print("  train %d  val %d" % (len(tr_b), len(va_b)), flush=True)
print("  box centre spread: x sd %.3f  y sd %.3f  (0.5-centred crops would be ~0.02)"
      % (va_b[:, 0].std(), va_b[:, 1].std()), flush=True)
print("  constant-box baseline IoU: %.3f"
      % iou(np.tile(mu, (len(va_b), 1)), va_b).mean(), flush=True)


def run(kind, T, J, W, seed, steps=500):
    torch.manual_seed(seed)
    net = Net(kind, T, J, W).to(DEV)
    npar = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    rng = np.random.default_rng(seed)
    net.train()
    for _ in range(steps):
        i = rng.integers(0, len(tr_b), 24)
        x = torch.cat([tt(tr_ir, i), tt(tr_vs, i)], 1)
        loss = F.l1_loss(net(x), torch.from_numpy(tr_b[i]).to(DEV))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(va_b), 24):
            sl = slice(i, min(i + 24, len(va_b)))
            x = torch.cat([tt(va_ir, sl), tt(va_vs, sl)], 1)
            outs.append(net(x).cpu().numpy())
    return float(iou(np.concatenate(outs), va_b).mean()), npar


print("", flush=True)
print("%-18s %7s %8s %8s" % ("arm", "params", "IoU", "sd"), flush=True)
ARMS = [("static x1", "static", 1, 4, 12),
        ("static x4", "static", 4, 4, 12),
        ("static x6", "static", 6, 4, 12),
        ("depth x4", "depth", 4, 4, 12),
        ("dyn x4 (J4W12)", "dyn", 4, 4, 12),
        ("dyn x4 (J8W32)", "dyn", 4, 8, 32)]
for tag, kind, T, J, W in ARMS:
    t0 = time.time()
    vals = [run(kind, T, J, W, s) for s in (0, 1)]
    a = np.array([v[0] for v in vals])
    print("%-18s %7d %8.3f %8.3f   (%.0fs)"
          % (tag, vals[0][1], a.mean(), a.std(), time.time() - t0), flush=True)