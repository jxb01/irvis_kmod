"""Two stage: optimise the kernel field per image, then regress it from features.

  stage 1  freeze the model, optimise c (J x 32 x 32) on each training image
  stage 2  train a coefficient network to predict those c* from the stem features
  eval     use the PREDICTED c

Two regressors: the plain one, and the large-receptive-field + positional one that
beat the static baseline in the previous run.
"""
import os
import sys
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
C, J, R = 16, 4, 32


def say(*a):
    print(*a, flush=True)


def boxes_for(name):
    p = os.path.join(ANN, name + ".xml")
    if not os.path.exists(p):
        return []
    t = open(p, encoding="utf-8", errors="replace").read()
    out = []
    for blk in t.split("<object>")[1:]:
        def tag(k):
            i = blk.find("<" + k + ">")
            if i < 0:
                return None
            j = blk.find("</" + k + ">", i)
            return blk[i + len(k) + 2:j]
        v = [tag(k) for k in ("xmin", "ymin", "xmax", "ymax")]
        if any(x is None for x in v):
            continue
        x1, y1, x2, y2 = [int(float(x)) for x in v]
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
        for _ in range(10):
            b = bx[int(rng.integers(len(bx)))]
            if b[2] - b[0] < 10 or b[3] - b[1] < 10:
                continue
            lx, hx = max(0, int(b[2] - PS)), min(int(b[0]), W0 - PS)
            ly, hy = max(0, int(b[3] - PS)), min(int(b[1]), H0 - PS)
            if hx < lx or hy < ly:
                continue
            x0 = int(rng.integers(lx, hx + 1))
            y0 = int(rng.integers(ly, hy + 1))
            x1, y1, x2, y2 = b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0
            if x1 < 1 or y1 < 1 or x2 > PS - 1 or y2 > PS - 1:
                continue
            picks.append((k, y0, x0, (x1 + x2) / 2 / PS, (y1 + y2) / 2 / PS,
                          (x2 - x1) / PS, (y2 - y1) / PS))
            break
    img = np.stack([np.stack([ir[k, a:a + PS, b:b + PS], vs[k, a:a + PS, b:b + PS]], 0)
                    for k, a, b, _c, _d, _e, _f in picks]).astype(np.float32) / 255.0
    box = np.array([p[3:] for p in picks], np.float32)
    return img, box


def head(h, hm, wh):
    B, Cc, Hh, Ww = h.shape
    p = torch.softmax(hm(h).view(B, -1), -1).view(B, 1, Hh, Ww)
    ys = (torch.arange(Hh, device=h.device, dtype=h.dtype) + 0.5) / Hh
    xs = (torch.arange(Ww, device=h.device, dtype=h.dtype) + 0.5) / Ww
    cy = (p.sum(3) * ys.view(1, 1, -1)).sum(2).squeeze(1)
    cx = (p.sum(2) * xs.view(1, 1, -1)).sum(2).squeeze(1)
    s = torch.sigmoid(wh(h.mean(dim=(2, 3))))
    return torch.stack([cx, cy, s[:, 0], s[:, 1]], 1)


class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(2, C, 3, padding=1)
        self.basis = nn.ModuleList([nn.Conv2d(C, C, 3, padding=1) for _ in range(J)])
        self.hm = nn.Conv2d(C, 1, 1)
        self.wh = nn.Linear(C, 2)

    def forward(self, x, c):
        h = self.stem(x)
        cu = F.interpolate(c, size=(PS, PS), mode="bilinear", align_corners=False)
        y = 0
        for j in range(J):
            y = y + cu[:, j:j + 1] * self.basis[j](h)
        return head(h + F.gelu(y), self.hm, self.wh)


class Reg(nn.Module):
    def __init__(self, wide=False):
        super().__init__()
        self.wide = wide
        cin = C + 2 if not wide else C + 2
        if wide:
            self.net = nn.Sequential(
                nn.Conv2d(cin, 12, 3, padding=4, dilation=4), nn.GELU(),
                nn.Conv2d(12, 12, 3, padding=8, dilation=8), nn.GELU(),
                nn.Conv2d(12, 12, 3, stride=2, padding=1), nn.GELU(),
                nn.Conv2d(12, J, 1))
        else:
            self.net = nn.Sequential(
                nn.Conv2d(cin, 12, 3, padding=1), nn.GELU(),
                nn.Conv2d(12, 12, 3, stride=2, padding=1), nn.GELU(),
                nn.Conv2d(12, J, 1))

    def forward(self, h):
        B, Cc, Hh, Ww = h.shape
        ys = torch.linspace(0, 1, Hh, device=h.device).view(1, 1, Hh, 1)
        xs = torch.linspace(0, 1, Ww, device=h.device).view(1, 1, 1, Ww)
        inp = torch.cat([h, ys.expand(B, 1, Hh, Ww), xs.expand(B, 1, Hh, Ww)], 1)
        out = self.net(inp)
        if out.shape[-1] != R:
            out = F.interpolate(out, size=(R, R), mode="bilinear", align_corners=False)
        return out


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


say("[data]")
tr_x, tr_b = build(600, 42, 0.0, 0.8)
va_x, va_b = build(120, 7, 0.8, 1.0)
Xtr = torch.from_numpy(tr_x).to(DEV)
Ttr = torch.from_numpy(tr_b).to(DEV)
Xva = torch.from_numpy(va_x).to(DEV)
say("  train %d val %d" % (len(Ttr), len(va_b)))

torch.manual_seed(0)
base = Base().to(DEV)
plain = Reg(False).to(DEV)
say("[warmup] end-to-end so the basis is not random")
opt = torch.optim.Adam(list(base.parameters()) + list(plain.parameters()), lr=2e-3)
rng = np.random.default_rng(0)
for _ in range(250):
    i = rng.integers(0, len(Xtr), 24)
    c = plain(base.stem(Xtr[i]))
    loss = F.l1_loss(base(Xtr[i], c), Ttr[i])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
for p in base.parameters():
    p.requires_grad_(False)
base.eval()

say("[stage 1] optimising c* per training image")
CSTAR = torch.zeros(len(Xtr), J, R, R)
for i in range(len(Xtr)):
    x, t = Xtr[i:i + 1], Ttr[i:i + 1]
    c = torch.zeros(1, J, R, R, device=DEV, requires_grad=True)
    o = torch.optim.Adam([c], lr=0.06)
    for _ in range(30):
        l = F.l1_loss(base(x, c), t)
        o.zero_grad(set_to_none=True)
        l.backward()
        o.step()
    CSTAR[i] = c.detach()[0].cpu()
    if (i + 1) % 150 == 0:
        say("   %d / %d" % (i + 1, len(Xtr)))
CSTAR = CSTAR.to(DEV)
mse_const = float(((CSTAR - CSTAR.mean(0, keepdim=True)) ** 2).mean())
say("  c*: mean %.3f sd %.3f spatial sd %.3f"
    % (float(CSTAR.mean()), float(CSTAR.std()), float(CSTAR.std(dim=(2, 3)).mean())))
say("  predicting the MEAN field would give MSE %.5f" % mse_const)


def stage2(reg, steps=400):
    opt = torch.optim.Adam(reg.parameters(), lr=2e-3)
    rng = np.random.default_rng(1)
    for step in range(steps):
        i = rng.integers(0, len(Xtr), 24)
        loss = F.mse_loss(reg(base.stem(Xtr[i])), CSTAR[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 200 == 0:
            say("   step %3d   MSE %.5f" % (step, float(loss.detach())))
    return reg


def evalc(reg):
    outs = []
    with torch.no_grad():
        for i in range(0, len(Xva), 24):
            sl = slice(i, min(i + 24, len(Xva)))
            c = reg(base.stem(Xva[sl]))
            outs.append(base(Xva[sl], c).cpu().numpy())
    return float(iou(np.concatenate(outs), va_b).mean())


say("[stage 2a] plain regressor")
rega = stage2(Reg(False).to(DEV))
say("[stage 2b] large-RF regressor")
regb = stage2(Reg(True).to(DEV))

with torch.no_grad():
    outs = []
    for i in range(0, len(Xva), 24):
        sl = slice(i, min(i + 24, len(Xva)))
        n = sl.stop - sl.start
        outs.append(base(Xva[sl], CSTAR[:1].expand(n, -1, -1, -1)).cpu().numpy())
const_iou = float(iou(np.concatenate(outs), va_b).mean())

say("")
say("%-44s %8s" % ("", "IoU"))
say("%-44s %8.4f" % ("one constant field", const_iou))
say("%-44s %8.4f" % ("stage 2a: plain regressor", evalc(rega)))
say("%-44s %8.4f" % ("stage 2b: large-RF regressor", evalc(regb)))
say("%-44s %8.4f" % ("oracle c tuned on the val image (reference)", 0.7602))