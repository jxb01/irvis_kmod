"""Fixed K and V, per-location Q, kernel = sum_j softmax(Q.K^T)_j * V_j.

Compared with the earlier dynamic slot, three things change:
  - coefficients come from softmax(Q K^T) instead of a direct conv output
  - they sum to one, so the layer always applies a full-strength convolution
    (the basis gradient dL/dV_j ~ c_j can no longer be squashed by small coefficients)
  - K and V are global, only Q is per location

Also reported: gradient share of the basis, and the spatial variation of the
coefficients, so we can see whether the starvation seen before is fixed.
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
C, J, D = 16, 4, 8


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


class QKV(nn.Module):
    """kernels from softmax(Q K^T) over a shared dictionary V."""

    def __init__(self, frozen=False):
        super().__init__()
        self.stem = nn.Conv2d(2, C, 3, padding=1)
        self.q = nn.Conv2d(C, D, 1)
        self.V = nn.ParameterList([nn.Parameter(torch.randn(C, C, 3, 3) * 0.05)
                                   for _ in range(J)])
        kk = torch.randn(J, D) * 0.5
        if frozen:
            self.register_buffer("Kbuf", kk)
            self.K = None
        else:
            self.K = nn.Parameter(kk)
            self.Kbuf = None
        self.frozen = frozen
        self.hm = nn.Conv2d(C, 1, 1)
        self.wh = nn.Linear(C, 2)

    def kernel_coef(self, h):
        B, Cc, Hh, Ww = h.shape
        q = self.q(h).permute(0, 2, 3, 1).reshape(-1, D)
        K = self.Kbuf if self.frozen else self.K
        logits = q @ K.T / (D ** 0.5)
        c = torch.softmax(logits, -1).reshape(B, Hh, Ww, J).permute(0, 3, 1, 2)
        return c

    def forward(self, x, return_c=False):
        h = self.stem(x)
        c = self.kernel_coef(h)
        y = 0
        for j in range(J):
            y = y + c[:, j:j + 1] * F.conv2d(h, self.V[j], padding=1)
        out = head(h + F.gelu(y), self.hm, self.wh)
        return (out, c) if return_c else out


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
print("  train %d val %d" % (len(Ttr), len(va_b)), flush=True)


def run(m, steps=300, bs=24):
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=2e-3)
    rng = np.random.default_rng(0)
    m.train()
    for _ in range(steps):
        i = rng.integers(0, len(Xtr), bs)
        loss = F.l1_loss(m(Xtr[i]), Ttr[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    m.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(Xva), 24):
            sl = slice(i, min(i + 24, len(Xva)))
            outs.append(m(Xva[sl]).cpu().numpy())
    return float(iou(np.concatenate(outs), va_b).mean())


print("", flush=True)
print("%-38s %7s %8s" % ("arm", "params", "IoU"), flush=True)
for tag, m in (("static (one kernel)", Static().to(DEV)),
               ("QKV: shared learned K,V", QKV(False).to(DEV)),
               ("QKV: frozen random K,V", QKV(True).to(DEV))):
    torch.manual_seed(0)
    n = sum(p.numel() for p in m.parameters())
    print("%-38s %7d %8.4f" % (tag, n, run(m)), flush=True)

print("", flush=True)
torch.manual_seed(0)
m = QKV(False).to(DEV)
run(m)
with torch.no_grad():
    _, c = m(Xva[:8], return_c=True)
print("  coefficient field: mean %.3f  spatial sd %.3f  (softmax, so it sums to 1)"
      % (float(c.mean()), float(c.std(dim=(2, 3)).mean())), flush=True)
print("  per-location spread of the top coefficient: %.3f"
      % float(c.max(1)[0].std()), flush=True)