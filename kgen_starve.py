"""Is the coefficient branch simply starved - both in gradient and in magnitude?

E12 measured this for cross-modal attention: the side path received 0.3-2% of the
gradient reaching the main path.  The coefficient net here is the same kind of soft,
per-location gating, so the same failure is plausible.

Measured: gradient share of the coefficient net vs the basis convs vs the stem/head,
and the magnitude of the coefficients (if c ~ 0, the whole layer is a no-op).
"""
import os
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CACHE = "D:/cp_dan/irvis_kmod/data_cache"
ANN = "D:/cp_dan/irvis_kmod/data_raw/flir/align/Annotations"
SPLIT = "D:/cp_dan/irvis_kmod/data_raw/flir/align"
PS, H0, W0 = 128, 256, 320
SX, SY = W0 / 640.0, H0 / 512.0
C, J = 16, 4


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


tr_ir = np.load(os.path.join(CACHE, "train_ir.npy"), mmap_mode="r")
tr_vs = np.load(os.path.join(CACHE, "train_vs.npy"), mmap_mode="r")
names = [l.strip() for l in open(os.path.join(SPLIT, "align_train.txt"),
                                encoding="utf-8", errors="replace") if l.strip()]
rng = np.random.default_rng(0)
picks = []
for k in rng.permutation(400):
    if len(picks) >= 240:
        break
    bx = boxes_for(names[k])
    if not bx:
        continue
    for _ in range(10):
        b = bx[int(rng.integers(len(bx)))]
        if b[2] - b[0] < 10 or b[3] - b[1] < 10:
            continue
        lo_x, hi_x = max(0, int(b[2] - PS)), min(int(b[0]), W0 - PS)
        lo_y, hi_y = max(0, int(b[3] - PS)), min(int(b[1]), H0 - PS)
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
img = np.stack([np.stack([tr_ir[k, a:a + PS, b:b + PS], tr_vs[k, a:a + PS, b:b + PS]], 0)
                for k, a, b, *_ in picks]).astype(np.float32) / 255.0
box = np.array([p[3:] for p in picks], np.float32)
X = torch.from_numpy(img).to(DEV)
T = torch.from_numpy(box).to(DEV)
print("[data] %s" % (tuple(X.shape),), flush=True)


class Model(nn.Module):
    def __init__(self, dyn):
        super().__init__()
        self.dyn = dyn
        self.stem = nn.Conv2d(2, C, 3, padding=1)
        if dyn:
            self.basis = nn.ModuleList([nn.Conv2d(C, C, 3, padding=1) for _ in range(J)])
            self.coef = nn.Sequential(nn.Conv2d(C, 12, 3, padding=1), nn.GELU(),
                                      nn.Conv2d(12, J, 1))
            nn.init.zeros_(self.coef[-1].weight)
            nn.init.zeros_(self.coef[-1].bias)
        else:
            self.conv = nn.Conv2d(C, C, 3, padding=1)
        self.hm = nn.Conv2d(C, 1, 1)
        self.wh = nn.Linear(C, 2)

    def forward(self, x):
        h = self.stem(x)
        if self.dyn:
            c = self.coef(h)
            y = 0
            for j in range(J):
                y = y + c[:, j:j + 1] * self.basis[j](h)
        else:
            c = None
            y = self.conv(h)
        h2 = h + F.gelu(y)
        B, Cc, Hh, Ww = h2.shape
        p = torch.softmax(self.hm(h2).view(B, -1), -1).view(B, 1, Hh, Ww)
        ys = (torch.arange(Hh, device=h2.device, dtype=h2.dtype) + 0.5) / Hh
        xs = (torch.arange(Ww, device=h2.device, dtype=h2.dtype) + 0.5) / Ww
        cy = (p.sum(3) * ys.view(1, 1, -1)).sum(2).squeeze(1)
        cx = (p.sum(2) * xs.view(1, 1, -1)).sum(2).squeeze(1)
        wh = torch.sigmoid(self.wh(h2.mean(dim=(2, 3))))
        return torch.stack([cx, cy, wh[:, 0], wh[:, 1]], 1), y, c


def train(m, steps_per=6):
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    m.train()
    for i in range(0, len(X), 16):
        sl = slice(i, min(i + 16, len(X)))
        for _ in range(steps_per):
            out, _, _ = m(X[sl])
            loss = F.l1_loss(out, T[sl])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    m.eval()


m = Model(True).to(DEV)
opt = torch.optim.Adam(m.parameters(), lr=2e-3)
m.train()
c_hist = []
for step in range(240):
    i = (step * 16) % len(X)
    sl = slice(i, i + 16)
    out, _, c = m(X[sl])
    loss = F.l1_loss(out, T[sl])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if c is not None and step % 40 == 0:
        with torch.no_grad():
            c_hist.append((step, float(c.abs().mean()), float(c.std(dim=(2, 3)).mean())))

print("", flush=True)
print("coefficient magnitude during training (init is zero-initialised):", flush=True)
for s, mag, sd in c_hist:
    print("  step %3d   mean|c| = %.6f   spatial sd = %.6f" % (s, mag, sd), flush=True)

m.eval()
out, y, c = m(X[:8])
loss = F.l1_loss(out, T[:8])
opt.zero_grad(set_to_none=True)
loss.backward()


def gnorm(mods):
    tot = 0.0
    for mod in mods:
        for p in mod.parameters():
            if p.grad is not None:
                tot += float(p.grad.norm() ** 2)
    return tot ** 0.5


g_coef = gnorm([m.coef])
g_basis = gnorm(list(m.basis))
g_main = gnorm([m.stem, m.hm, m.wh])
tot = (g_coef ** 2 + g_basis ** 2 + g_main ** 2) ** 0.5
print("", flush=True)
print("gradient L2 norm per branch (dyn model):", flush=True)
print("  coefficient net  %.3e   share %.1f%%" % (g_coef, 100 * (g_coef / tot) ** 2), flush=True)
print("  basis convs      %.3e   share %.1f%%" % (g_basis, 100 * (g_basis / tot) ** 2), flush=True)
print("  stem + head      %.3e   share %.1f%%" % (g_main, 100 * (g_main / tot) ** 2), flush=True)
print("  ratio coef/main  %.3f" % (g_coef / (g_main + 1e-12)), flush=True)

with torch.no_grad():
    _, yy, _ = m(X[:8])
    _, ys_, _ = m(X[:8])
    print("", flush=True)
    print("  mean|y| (the layer output before residual) = %.4f" % float(yy.abs().mean()), flush=True)
    print("  mean|h| (the residual base)               = %.4f" % float(m.stem(X[:8]).abs().mean()), flush=True)
    print("  ratio |y|/|h|                             = %.3f"
          % float(yy.abs().mean() / (m.stem(X[:8]).abs().mean() + 1e-12)), flush=True)