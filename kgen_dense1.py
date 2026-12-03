"""Does DENSE per-location supervision make the generated kernel identifiable?

Diagnosis so far: the box label gives 4 constraints on a 4096-value kernel field, so
the kernel is unidentifiable and everything collapses.  YOLO-style training differs
not by the choice head but by supervising every location (objectness), i.e. ~16k
constraints instead of 4.

Test: same architecture, add an auxiliary objectness loss on a per-location map, then
compare a fixed kernel against the per-location dynamic kernel.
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
                          (x2 - x1) / PS, (y2 - y1) / PS, x1, y1, x2, y2))
            break
    img = np.stack([np.stack([ir[k, a:a + PS, b:b + PS], vs[k, a:a + PS, b:b + PS]], 0)
                    for k, a, b in [(p[0], p[1], p[2]) for p in picks]]).astype(np.float32) / 255.0
    box = np.array([p[3:7] for p in picks], np.float32)
    mask = np.zeros((len(picks), 1, PS, PS), np.float32)
    for i, p in enumerate(picks):
        x1, y1, x2, y2 = [int(round(v)) for v in p[7:11]]
        mask[i, 0, max(y1, 0):min(y2, PS), max(x1, 0):min(x2, PS)] = 1.0
    return img, box, mask


def head(h, hm, wh):
    B, Cc, Hh, Ww = h.shape
    p = torch.softmax(hm(h).view(B, -1), -1).view(B, 1, Hh, Ww)
    ys = (torch.arange(Hh, device=h.device, dtype=h.dtype) + 0.5) / Hh
    xs = (torch.arange(Ww, device=h.device, dtype=h.dtype) + 0.5) / Ww
    cy = (p.sum(3) * ys.view(1, 1, -1)).sum(2).squeeze(1)
    cx = (p.sum(2) * xs.view(1, 1, -1)).sum(2).squeeze(1)
    s = torch.sigmoid(wh(h.mean(dim=(2, 3))))
    return torch.stack([cx, cy, s[:, 0], s[:, 1]], 1)


class Net(nn.Module):
    def __init__(self, dyn, coarse=0):
        super().__init__()
        self.dyn, self.coarse = dyn, coarse
        self.stem = nn.Conv2d(2, C, 3, padding=1)
        self.basis = nn.ModuleList([nn.Conv2d(C, C, 3, padding=1) for _ in range(J)])
        if dyn:
            self.coef = nn.Sequential(nn.Conv2d(C, 12, 3, padding=1), nn.GELU(),
                                      nn.Conv2d(12, J, 1))
            nn.init.zeros_(self.coef[-1].weight)
            nn.init.zeros_(self.coef[-1].bias)
        self.hm = nn.Conv2d(C, 1, 1)
        self.obj = nn.Conv2d(C, 1, 1)
        self.wh = nn.Linear(C, 2)

    def forward(self, x):
        h = self.stem(x)
        if self.dyn:
            c = self.coef(h)
        else:
            c = torch.zeros(h.shape[0], J, 1, 1, device=h.device)
        y = 0
        for j in range(J):
            y = y + c[:, j:j + 1] * self.basis[j](h)
        h2 = h + F.gelu(y)
        return head(h2, self.hm, self.wh), self.obj(h2)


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
tr_x, tr_b, tr_m = build(900, 42, 0.0, 0.8)
va_x, va_b, va_m = build(80, 7, 0.8, 1.0)
Xtr = torch.from_numpy(tr_x).to(DEV)
Ttr = torch.from_numpy(tr_b).to(DEV)
Mtr = torch.from_numpy(tr_m).to(DEV)
Xva = torch.from_numpy(va_x).to(DEV)
Mva = torch.from_numpy(va_m).to(DEV)
say("  train %d val %d  object pixels %.1f%%"
    % (len(Ttr), len(va_b), 100 * float(Mtr.mean())))


def run(dyn, lam, steps=350, bs=24):
    torch.manual_seed(0)
    m = Net(dyn).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    rng = np.random.default_rng(0)
    m.train()
    for _ in range(steps):
        i = rng.integers(0, len(Xtr), bs)
        bx, ob = m(Xtr[i])
        loss = F.l1_loss(bx, Ttr[i])
        if lam > 0:
            pw = torch.tensor([20.0], device=DEV)
            loss = loss + lam * F.binary_cross_entropy_with_logits(ob, Mtr[i], pos_weight=pw)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    m.eval()
    outs, ob_iou = [], []
    with torch.no_grad():
        for i in range(0, len(Xva), 24):
            sl = slice(i, min(i + 24, len(Xva)))
            bx, ob = m(Xva[sl])
            outs.append(bx.cpu().numpy())
            pr = (torch.sigmoid(ob) > 0.5).float()
            gt = Mva[sl]
            inter = (pr * gt).sum(dim=(1, 2, 3))
            uni = ((pr + gt) > 0).float().sum(dim=(1, 2, 3))
            ob_iou.append((inter / (uni + 1e-8)).cpu().numpy())
    return (float(iou(np.concatenate(outs), va_b).mean()),
            float(np.concatenate(ob_iou).mean()))


say("")
say("%-40s %8s %8s" % ("arm", "box IoU", "obj IoU"))
for tag, dyn, lam in (("static, box loss only", False, 0.0),
                      ("static + dense objectness", False, 0.5),
                      ("dyn kernel, box loss only", True, 0.0),
                      ("dyn kernel + dense objectness", True, 0.5)):
    a, o = run(dyn, lam)
    say("%-40s %8.4f %8.4f" % (tag, a, o))