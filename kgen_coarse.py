"""Predict the coefficient field at low resolution.

Part 1  oracle upper bound at several coefficient resolutions  (how much spatial
        detail does the 0.505 oracle actually need?)
Part 2  end-to-end prediction where the hypernetwork runs on a strided (downsampled)
        feature map, so its output is a coarse field that gets upsampled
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
C, J = 16, 4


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


def up(c, r):
    if r == PS:
        return c
    return F.interpolate(c, size=(PS, PS), mode="bilinear", align_corners=False)


class Dyn(nn.Module):
    """coef_res > 0 : hypernetwork on a strided map, output upsampled."""

    def __init__(self, coef_res=0):
        super().__init__()
        self.coef_res = coef_res
        self.stem = nn.Conv2d(2, C, 3, padding=1)
        self.basis = nn.ModuleList([nn.Conv2d(C, C, 3, padding=1) for _ in range(J)])
        if coef_res in (0, PS):
            self.coef = nn.Sequential(nn.Conv2d(C, 12, 3, padding=1), nn.GELU(),
                                      nn.Conv2d(12, J, 1))
        else:
            n = 0
            layers = []
            ch = C
            while PS >> n > coef_res:
                layers += [nn.Conv2d(ch, 12, 3, stride=2, padding=1), nn.GELU()]
                ch = 12
                n += 1
            layers += [nn.Conv2d(ch, J, 1)]
            self.coef = nn.Sequential(*layers)
        last = self.coef[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.hm = nn.Conv2d(C, 1, 1)
        self.wh = nn.Linear(C, 2)

    def forward(self, x, c_free=None):
        h = self.stem(x)
        if c_free is not None:
            c = up(c_free, self.coef_res or PS)
        else:
            c = self.coef(h)
            if self.coef_res not in (0, PS):
                c = up(c, self.coef_res)
        y = 0
        for j in range(J):
            y = y + c[:, j:j + 1] * self.basis[j](h)
        return head(h + F.gelu(y), self.hm, self.wh)


class Static(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(2, C, 3, padding=1)
        self.conv = nn.Conv2d(C, C, 3, padding=1)
        self.hm = nn.Conv2d(C, 1, 1)
        self.wh = nn.Linear(C, 2)

    def forward(self, x):
        h = self.stem(x)
        return head(h + F.gelu(self.conv(h)), self.hm, self.wh)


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
tr_x, tr_b = build(1200, 42, 0.0, 0.8)
va_x, va_b = build(120, 7, 0.8, 1.0)
Xtr = torch.from_numpy(tr_x).to(DEV)
Ttr = torch.from_numpy(tr_b).to(DEV)
Xva = torch.from_numpy(va_x).to(DEV)
Tva = torch.from_numpy(va_b).to(DEV)
print("  train %d val %d" % (len(Ttr), len(Tva)), flush=True)


def train_model(m, steps=300, bs=24):
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    rng = np.random.default_rng(0)
    m.train()
    for _ in range(steps):
        i = rng.integers(0, len(Xtr), bs)
        loss = F.l1_loss(m(Xtr[i]), Ttr[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    m.eval()


def eval_plain(m):
    outs = []
    with torch.no_grad():
        for i in range(0, len(Xva), 24):
            sl = slice(i, min(i + 24, len(Xva)))
            outs.append(m(Xva[sl]).cpu().numpy())
    return float(iou(np.concatenate(outs), va_b).mean())


def eval_oracle(m, res, steps=40):
    outs = []
    for i in range(len(Xva)):
        x, t = Xva[i:i + 1], Tva[i:i + 1]
        cf = torch.zeros(1, J, res, res, device=DEV, requires_grad=True)
        opt = torch.optim.Adam([cf], lr=0.05)
        for _ in range(steps):
            l = F.l1_loss(m(x, c_free=cf), t)
            opt.zero_grad(set_to_none=True)
            l.backward()
            opt.step()
        with torch.no_grad():
            outs.append(m(x, c_free=cf).cpu().numpy())
    return float(iou(np.concatenate(outs), va_b).mean())


torch.manual_seed(0)
st = Static().to(DEV)
train_model(st)
print("", flush=True)
print("[static]                 IoU %.4f" % eval_plain(st), flush=True)

print("", flush=True)
print("--- Part 1: oracle at different coefficient resolutions ---", flush=True)
for r in (PS, 32, 16, 8):
    torch.manual_seed(0)
    dn = Dyn(coef_res=r).to(DEV)
    train_model(dn)
    plain = eval_plain(dn)
    ora = eval_oracle(dn, r)
    print("  coef grid %3dx%-3d  predicted %.4f   oracle %.4f   (values/sample %d)"
          % (r, r, plain, ora, J * r * r), flush=True)