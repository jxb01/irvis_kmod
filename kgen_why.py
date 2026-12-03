"""Why does the per-location kernel add nothing?  Clean measurement.

Fix for two bugs in the previous attempts:
  - the target boxes were random, so the demand metric was not reproducible
    (cos^2 swung between 0.29 and 0.89); now they are real annotated boxes
  - batch sizes differed between the demand and the supply computation

Three quantities, all in the per-output-channel kernel space (C_in*9 = 144):
  demand   : g_p = d(loss)/d(per-location kernel)     what each location wants
  capacity : span of the J basis kernels              what the model can express
  supply   : dK(p) = sum_j c_j(p) A_j                 what the hypernet produces
"""
import os
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
torch.manual_seed(0)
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
    if len(picks) >= 320:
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
print("[data] %s  boxes: centre sd x %.3f y %.3f"
      % (tuple(img.shape), box[:, 0].std(), box[:, 1].std()), flush=True)

X = torch.from_numpy(img).to(DEV)
T = torch.from_numpy(box).to(DEV)


def head(h):
    B, Cc, Hh, Ww = h.shape
    p = torch.softmax(nn.functional.conv2d(h, torch.zeros(1, Cc, 1, 1, device=h.device)).view(B, -1), -1)
    return p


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
            if y.requires_grad:
                y.retain_grad()
        else:
            y = self.conv(h)
            if y.requires_grad:
                y.retain_grad()
        h2 = h + F.gelu(y)
        B, Cc, Hh, Ww = h2.shape
        p = torch.softmax(self.hm(h2).view(B, -1), -1).view(B, 1, Hh, Ww)
        ys = (torch.arange(Hh, device=h2.device, dtype=h2.dtype) + 0.5) / Hh
        xs = (torch.arange(Ww, device=h2.device, dtype=h2.dtype) + 0.5) / Ww
        cy = (p.sum(3) * ys.view(1, 1, -1)).sum(2).squeeze(1)
        cx = (p.sum(2) * xs.view(1, 1, -1)).sum(2).squeeze(1)
        wh = torch.sigmoid(self.wh(h2.mean(dim=(2, 3))))
        return torch.stack([cx, cy, wh[:, 0], wh[:, 1]], 1), y, h, c if self.dyn else None


def train(m):
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    m.train()
    for i in range(0, len(X), 16):
        sl = slice(i, min(i + 16, len(X)))
        for _ in range(6):
            out, _, _, _ = m(X[sl])
            loss = F.l1_loss(out, T[sl])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    m.eval()


st = Model(False).to(DEV)
train(st)
sl = slice(0, 16)
out, y, h, _ = st(X[sl])
st.zero_grad(set_to_none=True)
F.l1_loss(out, T[sl]).backward()
gy = y.grad.view(16, C, -1)
pat = F.unfold(h, 3, padding=1)
g = torch.einsum("bcp,bkp->pk", gy, pat).detach()                  # (HW, C*9)
gbar = g.mean(0)
cs = (g @ gbar) / (g.norm(dim=1) * gbar.norm() + 1e-12)
print("", flush=True)
print("[demand]   cos(g_p, mean) mean %+.3f   cos^2 %.3f   cos>0.9: %.1f%%"
      % (float(cs.mean()), float((cs ** 2).mean()),
         100 * float((cs > 0.9).float().mean())), flush=True)

dn = Model(True).to(DEV)
train(dn)
with torch.no_grad():
    outd, _, _, cd = dn(X[:16])
    outs, _, _, _ = st(X[:16])
print("[train]   static L1 %.4f   dyn L1 %.4f"
      % (float(F.l1_loss(outs, T[:16])), float(F.l1_loss(outd, T[:16]))), flush=True)

# --- everything below is measured ON THE DYN MODEL ITSELF (self-consistent) ---
dn.zero_grad(set_to_none=True)
outd2, yd, hd, cdd = dn(X[:16])
F.l1_loss(outd2, T[:16]).backward()
gyd = yd.grad.view(16, C, -1)
patd = F.unfold(hd, 3, padding=1)
A = torch.stack([b.weight for b in dn.basis]).detach()
cp = cdd.permute(0, 2, 3, 1).reshape(-1, J)
acc, sup = [], []
for oc in range(4):
    gc = torch.einsum("bp,bkp->pk", gyd[:, oc, :], patd).detach()
    Bc = A[:, oc].reshape(J, -1)
    co = gc @ Bc.T @ torch.linalg.inv(Bc @ Bc.T + 1e-8 * torch.eye(J, device=DEV))
    acc.append(float(((co @ Bc).norm(dim=1) ** 2).sum() / (gc.norm(dim=1) ** 2).sum()))
    with torch.no_grad():
        dK = (cp @ Bc).view(16, -1, Bc.shape[1]).mean(0)
        gs = gc / (gc.norm(dim=1, keepdim=True) + 1e-12)
        ds = dK / (dK.norm(dim=1, keepdim=True) + 1e-12)
        sup.append(float((gs * ds).sum(1).mean()))
gbar = torch.stack([torch.einsum("bp,bkp->pk", gyd[:, oc, :], patd).mean(0)
                    for oc in range(4)]).mean(0)
csd = (gd_all := torch.stack([torch.einsum("bp,bkp->pk", gyd[:, oc, :], patd)
                              for oc in range(4)]).mean(0))
cbar = csd.mean(0)
cc = (csd @ cbar) / (csd.norm(dim=1) * cbar.norm() + 1e-12)
print("[demand*]  dyn's own: cos^2 vs one shared direction %.3f" % float((cc ** 2).mean()), flush=True)
print("[capacity] dyn's demand inside span(B)        %.3f" % (sum(acc) / len(acc)), flush=True)
# ceiling: the BEST 4-dim subspace (PCA of the demand) - what J=4 could reach at most
gc0 = torch.einsum("bp,bkp->pk", gyd[:, 0, :], patd).detach().double()
cov = (gc0.T @ gc0) / gc0.shape[0]
ev = torch.linalg.eigvalsh(cov).flip(0).clamp(min=0)
print("[ceiling]  best possible 4-dim basis covers     %.3f"
      % float(ev[:J].sum() / ev.sum()), flush=True)
print("[ceiling]  best possible 16-dim basis covers    %.3f"
      % float(ev[:16].sum() / ev.sum()), flush=True)
print("[ceiling]  variance rank: top1 %.3f  top4 %.3f  top16 %.3f"
      % (float(ev[0] / ev.sum()), float(ev[:4].sum() / ev.sum()),
         float(ev[:16].sum() / ev.sum())), flush=True)
print("[supply]   cos(dyn demand, produced kernel)   %+.3f" % (sum(sup) / len(sup)), flush=True)
with torch.no_grad():
    dKa = (cp @ A.reshape(J, -1))
    var = float((dKa - dKa.mean(0, keepdim=True)).norm(dim=1).mean()
                / (dKa.norm(dim=1).mean() + 1e-12))
print("[supply]   spatial variation of produced kernel %.3f" % var, flush=True)