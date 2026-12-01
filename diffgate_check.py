"""Is the tiny diffgate simply learning max(a, b)?"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import realdata
import metrics as M
from nets import FusionNet
from bench_fusion import l_fuse

torch.set_num_threads(4)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.cuda.set_per_process_memory_fraction(0.45, 0)
H = W = 128
BS = 8
C = 16


def conv(ci, co, k=3):
    return nn.Conv2d(ci, co, k, padding=k // 2)


class DiffGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(conv(6, C), nn.GELU(), conv(C, C), nn.GELU(),
                                 nn.Conv2d(C, 1, 1))
        self.lam = nn.Parameter(torch.zeros(1))

    def forward(self, a, b):
        hp_a = a - F.avg_pool2d(a, 5, 1, 2)
        hp_b = b - F.avg_pool2d(b, 5, 1, 2)
        ea = F.avg_pool2d(hp_a * hp_a, 5, 1, 2)
        eb = F.avg_pool2d(hp_b * hp_b, 5, 1, 2)
        g = torch.tanh(self.net(torch.cat([a, b, hp_a, hp_b, ea, eb], 1)))
        return (0.5 * (a + b) + 0.5 * g * (a - b)).clamp(1e-3, 1 - 1e-3), g


def get(d, idx):
    return (torch.from_numpy(d["ir"][idx]).unsqueeze(1).to(DEV),
            torch.from_numpy(d["vs"][idx]).unsqueeze(1).to(DEV))


tr = realdata.build_data(4000, H, W, False, 424242)
ev = realdata.build_data(96, H, W, False, 999123)

torch.manual_seed(0)
teacher = FusionNet(kind="ctx_hp", C=12, J=4, d=8, blocks=2, w=5, heads="img").to(DEV)
opt = torch.optim.Adam(teacher.parameters(), lr=2e-3)
rng = np.random.default_rng(0)
teacher.train()
for _ in range(600):
    idx = rng.integers(0, 4000, BS)
    ir, vs = get(tr, idx)
    loss = l_fuse(ir, vs, teacher(ir, vs)["img"])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
teacher.eval()

torch.manual_seed(1)
net = DiffGate().to(DEV)
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
rng = np.random.default_rng(1)
net.train()
for _ in range(800):
    idx = rng.integers(0, 4000, BS)
    ir, vs = get(tr, idx)
    with torch.no_grad():
        tgt = teacher(ir, vs)["img"]
    out, g = net(ir, vs)
    loss = (out - tgt).abs().mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
net.eval()

fms = [M.FusionMetrics(ev["ir"][i], ev["vs"][i]) for i in range(96)]


def score(imgs):
    vals = {k: [] for k in ("MI", "NCIE", "Qabf", "Qp", "Qy", "VIF")}
    for i in range(96):
        mv = fms[i](imgs[i])
        for k in vals:
            vals[k].append(mv[k])
    return [np.mean(vals[k]) for k in ("MI", "NCIE", "Qabf", "Qp", "Qy", "VIF")]


pred, mx, mn, mean_ = [], [], [], []
gcorr_sign, gcorr_bright = [], []
with torch.no_grad():
    for i in range(0, 96, BS):
        idx = np.arange(i, min(i + BS, 96))
        ir, vs = get(ev, idx)
        out, g = net(ir, vs)
        pred.append(out.cpu().numpy()[:, 0])
        mx.append(torch.maximum(ir, vs).cpu().numpy()[:, 0])
        mn.append(torch.minimum(ir, vs).cpu().numpy()[:, 0])
        mean_.append((0.5 * (ir + vs)).cpu().numpy()[:, 0])
        gs = torch.sign(ir - vs).cpu().numpy()[:, 0]
        gg = g.cpu().numpy()[:, 0]
        gcorr_sign.append(float(np.corrcoef(gg.ravel(), gs.ravel())[0, 1]))
pred = np.concatenate(pred); mx = np.concatenate(mx); mn = np.concatenate(mn)
mean_ = np.concatenate(mean_)

print("%-18s %6s %6s %6s %6s %6s %6s" % ("image", "MI", "NCIE", "Qabf", "Qp", "Qy", "VIF"))
for tag, imgs in (("max(IR,VIS)", mx), ("min(IR,VIS)", mn), ("mean", mean_),
                  ("diffgate", pred)):
    print("%-18s %6.2f %6.3f %6.3f %6.3f %6.3f %6.3f" % (tag, *score(imgs)))
print("")
print("corr(g, sign(IR-VIS)) = %+.3f" % np.mean(gcorr_sign))
print("mean |diffgate - max| = %.4f   mean |diffgate - mean| = %.4f"
      % (np.abs(pred - mx).mean(), np.abs(pred - mean_).mean()))
print("fraction of pixels where |g| > 0.9: %.1f%%"
      % (100 * (np.abs(np.concatenate([np.zeros(1)])) > 0).mean()))