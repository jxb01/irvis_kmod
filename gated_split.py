"""Coarse/detail split: give the two weak branches an easier, well-defined sub-target.

Motivation: with 4.8k parameters a branch cannot reproduce a full-detail image, so its
error is large everywhere and the gate can only choose between two bad options.  The
low-frequency band, however, is the part both modalities share, so it is cheap to
produce and it is a NON-ARBITRARY shared target (unlike an arbitrary latent).

    T_low  = blur(T)          both branches must reproduce it  (calibration / consensus)
    T_high = T - T_low        complementary, arbitrated per pixel by the gate

    F = mean(coarse_A, coarse_B) + g*det_A + (1-g)*det_B
"""
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import realdata
import metrics as M
from nets import FusionNet
from bench_fusion import l_fuse
from diffmetrics import blur

torch.set_num_threads(4)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.cuda.set_per_process_memory_fraction(0.45, 0)
H = W = 128
BS = 8
C = 16


def conv(ci, co, k=3):
    return nn.Conv2d(ci, co, k, padding=k // 2)


class Branch2(nn.Module):
    """one modality -> (coarse, detail)"""
    def __init__(self, c=C):
        super().__init__()
        self.trunk = nn.Sequential(conv(1, c), nn.GELU(), conv(c, c), nn.GELU(),
                                   conv(c, c), nn.GELU())
        self.coarse = nn.Conv2d(c, 1, 1)
        self.detail = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        f = self.trunk(x)
        return torch.sigmoid(self.coarse(f)), 0.5 * torch.tanh(self.detail(f)), f


class GatedSplit(nn.Module):
    def __init__(self, c=C):
        super().__init__()
        self.a = Branch2(c)
        self.b = Branch2(c)
        self.gate = nn.Sequential(conv(2 * c, c, 1), nn.GELU(), nn.Conv2d(c, 1, 1))

    def forward(self, ir, vs):
        ca, da, fa = self.a(ir)
        cb, db, fb = self.b(vs)
        g = torch.sigmoid(self.gate(torch.cat([fa, fb], 1)))
        coarse = 0.5 * (ca + cb)
        return ca, cb, da, db, g, (coarse + g * da + (1 - g) * db).clamp(1e-3, 1 - 1e-3)


def get(d, idx):
    return (torch.from_numpy(d["ir"][idx]).unsqueeze(1).to(DEV),
            torch.from_numpy(d["vs"][idx]).unsqueeze(1).to(DEV))


print("[data]", flush=True)
tr = realdata.build_data(4000, H, W, False, 424242)
ev = realdata.build_data(96, H, W, False, 999123)

print("[teacher]", flush=True)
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

print("[student] coarse/detail split", flush=True)
torch.manual_seed(1)
net = GatedSplit().to(DEV)
nst = sum(p.numel() for p in net.parameters())
print("  student params %d" % nst, flush=True)
opt = torch.optim.Adam(net.parameters(), lr=2e-3)
rng = np.random.default_rng(1)
t0 = time.time()
net.train()
for step in range(600):
    idx = rng.integers(0, 4000, BS)
    ir, vs = get(tr, idx)
    with torch.no_grad():
        tgt = teacher(ir, vs)["img"]
        t_low = blur(tgt, 11, 2.5)
        t_high = tgt - t_low
    ca, cb, da, db, g, fused = net(ir, vs)
    ea = blur((da - t_high) ** 2, 11, 1.5)
    eb = blur((db - t_high) ** 2, 11, 1.5)
    g_star = (eb / (ea + eb + 1e-8)).clamp(1e-3, 1 - 1e-3)
    l_coarse = (ca - t_low).abs().mean() + (cb - t_low).abs().mean()
    l_detail = (da - t_high).abs().mean() + (db - t_high).abs().mean()
    l_final = (fused - tgt).abs().mean()
    l_gate = F.binary_cross_entropy(g.clamp(1e-6, 1 - 1e-6), g_star)
    ent = (-(g * torch.log(g + 1e-8) + (1 - g) * torch.log(1 - g + 1e-8))).mean()
    loss = l_coarse + l_detail + 2.0 * l_final + 0.5 * l_gate + 0.02 * ent
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
print("  trained in %.0fs" % (time.time() - t0), flush=True)


def run(mode):
    net.eval()
    teacher.eval()
    outs, gates = [], []
    with torch.no_grad():
        for i in range(0, 96, BS):
            idx = np.arange(i, min(i + BS, 96))
            ir, vs = get(ev, idx)
            tgt = teacher(ir, vs)["img"]
            t_low = blur(tgt, 11, 2.5)
            t_high = tgt - t_low
            ca, cb, da, db, g, fused = net(ir, vs)
            coarse = 0.5 * (ca + cb)
            if mode == "pred":
                f = fused
            elif mode == "half":
                f = (coarse + 0.5 * da + 0.5 * db)
            elif mode == "oracle":
                ea = blur((da - t_high) ** 2, 11, 1.5)
                eb = blur((db - t_high) ** 2, 11, 1.5)
                go = eb / (ea + eb + 1e-8)
                f = coarse + go * da + (1 - go) * db
                g = go
            elif mode == "coarseonly":
                f = coarse
            elif mode == "teacher":
                f = tgt
            outs.append(f.clamp(0, 1).cpu().numpy()[:, 0])
            gates.append(g.cpu().numpy()[:, 0])
    return np.concatenate(outs), np.concatenate(gates)


fms = [M.FusionMetrics(ev["ir"][i], ev["vs"][i]) for i in range(96)]
print("", flush=True)
print("%-12s %6s %6s %6s %6s %6s %6s" % ("variant", "MI", "NCIE", "Qabf", "Qp", "Qy", "VIF"),
      flush=True)
for mode, tag in (("teacher", "teacher"), ("coarseonly", "coarse only"),
                  ("half", "gate=0.5"), ("pred", "gate=pred"), ("oracle", "gate=oracle")):
    f, g = run(mode)
    vals = {k: [] for k in ("MI", "NCIE", "Qabf", "Qp", "Qy", "VIF")}
    for i in range(96):
        mv = fms[i](f[i])
        for k in vals:
            vals[k].append(mv[k])
    print("%-12s %6.2f %6.3f %6.3f %6.3f %6.3f %6.3f"
          % (tag, *[np.mean(vals[k]) for k in ("MI", "NCIE", "Qabf", "Qp", "Qy", "VIF")]),
          flush=True)
    if mode == "pred":
        print("   gate: mean %.3f  sd %.3f  frac<0.2 %.1f%%  frac>0.8 %.1f%%"
              % (g.mean(), g.std(), 100 * (g < 0.2).mean(), 100 * (g > 0.8).mean()),
              flush=True)