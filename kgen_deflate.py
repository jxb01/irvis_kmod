"""Is the oracle gain really about per-location kernels, or about per-image label fitting?

Four per-image adaptations, all on the val image, all starting from the same model:

  A  full coefficient field   J x 32 x 32 = 4096 free values
  B  head only                the few head parameters
  C  the four box numbers     nothing but the output
  D  transfer                 c* optimised on a DIFFERENT image

If B or C already reach what A reaches, the kernel field is not what is doing the
work, and the oracle says nothing about per-location kernels.
"""
import os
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

    def feat(self, x):
        return self.stem(x)

    def forward(self, x, c, tuned_h=None):
        h = self.stem(x)
        cu = F.interpolate(c, size=(PS, PS), mode="bilinear", align_corners=False)
        y = 0
        for j in range(J):
            y = y + cu[:, j:j + 1] * self.basis[j](h)
        h2 = h + F.gelu(y)
        if tuned_h is not None:
            p = torch.softmax(F.conv2d(h2, tuned_h[0], tuned_h[1]).view(x.shape[0], -1), -1)
            Hh = Ww = PS
            p = p.view(-1, 1, Hh, Ww)
            ys = (torch.arange(Hh, device=x.device, dtype=x.dtype) + 0.5) / Hh
            xs = (torch.arange(Ww, device=x.device, dtype=x.dtype) + 0.5) / Ww
            cy = (p.sum(3) * ys.view(1, 1, -1)).sum(2).squeeze(1)
            cx = (p.sum(2) * xs.view(1, 1, -1)).sum(2).squeeze(1)
            s = torch.sigmoid(self.wh(h2.mean(dim=(2, 3))))
            return torch.stack([cx, cy, s[:, 0], s[:, 1]], 1)
        return head(h2, self.hm, self.wh)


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
va_x, va_b = build(80, 7, 0.8, 1.0)
Xtr = torch.from_numpy(tr_x).to(DEV)
Ttr = torch.from_numpy(tr_b).to(DEV)
Xva = torch.from_numpy(va_x).to(DEV)
Tva = torch.from_numpy(va_b).to(DEV)
say("  train %d val %d" % (len(Ttr), len(va_b)))

torch.manual_seed(0)
base = Base().to(DEV)
plain = nn.Sequential(nn.Conv2d(C, 12, 3, padding=1), nn.GELU(),
                      nn.Conv2d(12, J, 1)).to(DEV)
opt = torch.optim.Adam(list(base.parameters()) + list(plain.parameters()), lr=2e-3)
rng = np.random.default_rng(0)
for _ in range(250):
    i = rng.integers(0, len(Xtr), 24)
    c = F.interpolate(plain(base.feat(Xtr[i])), size=(R, R), mode="bilinear",
                      align_corners=False)
    loss = F.l1_loss(base(Xtr[i], c), Ttr[i])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
for p in base.parameters():
    p.requires_grad_(False)
base.eval()
say("[warmup done]")

STEPS = 30


def oracle_c(x, t):
    c = torch.zeros(1, J, R, R, device=DEV, requires_grad=True)
    o = torch.optim.Adam([c], lr=0.06)
    for _ in range(STEPS):
        l = F.l1_loss(base(x, c), t)
        o.zero_grad(set_to_none=True)
        l.backward()
        o.step()
    return c.detach()


def oracle_head(x, t):
    h = base.stem(x)
    c = torch.zeros(1, J, R, R, device=DEV)
    w = base.hm.weight.detach().clone().requires_grad_(True)
    b = base.hm.bias.detach().clone().requires_grad_(True)
    o = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(STEPS):
        out = base(x, c, tuned_h=(w, b))
        l = F.l1_loss(out, t)
        o.zero_grad(set_to_none=True)
        l.backward()
        o.step()
    with torch.no_grad():
        return base(x, c, tuned_h=(w, b))


def oracle_box(x, t):
    b = torch.tensor([[0.5, 0.5, 0.2, 0.2]], device=DEV, requires_grad=True)
    o = torch.optim.Adam([b], lr=0.05)
    for _ in range(STEPS):
        l = F.l1_loss(b, t)
        o.zero_grad(set_to_none=True)
        l.backward()
        o.step()
    return b.detach()


res = {k: [] for k in ("A", "B", "C", "D", "none")}
say("[pass 1] c* for every val image")
cs = []
for i in range(len(Xva)):
    cs.append(oracle_c(Xva[i:i + 1], Tva[i:i + 1]))
    if (i + 1) % 20 == 0:
        say("   %d / %d" % (i + 1, len(Xva)))
say("[pass 2] per-image adaptations")
for i in range(len(Xva)):
    x, t = Xva[i:i + 1], Tva[i:i + 1]
    with torch.no_grad():
        res["none"].append(base(x, torch.zeros(1, J, R, R, device=DEV)).cpu().numpy())
        res["A"].append(base(x, cs[i]).cpu().numpy())
        res["D"].append(base(x, cs[(i + 1) % len(cs)]).cpu().numpy())
    res["B"].append(oracle_head(x, t).cpu().numpy())
    res["C"].append(oracle_box(x, t).cpu().numpy())
    if (i + 1) % 20 == 0:
        say("   %d / %d" % (i + 1, len(Xva)))

say("")
say("%-46s %8s" % ("per-image adaptation", "IoU"))
for k, tag in (("none", "no adaptation (effective dynamic field, untuned)"),
               ("A", "A  full coefficient field (4096 values)"),
               ("B", "B  head only"),
               ("C", "C  the four box numbers only"),
               ("D", "D  coefficient field from ANOTHER image")):
    say("%-46s %8.4f" % (tag, float(iou(np.concatenate(res[k]), va_b).mean())))