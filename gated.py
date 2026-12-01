"""Two independent single-modality estimators + error-supervised per-pixel gate.

Why a teacher: in unsupervised fusion the target max(I,V) is computable from the
inputs, so "estimate it and arbitrate" would be a tautology at test time.  A teacher
defines a non-trivial target that a single modality cannot compute alone, which is
what makes the per-branch error meaningful.

   branch_A(IR)  -> y_A   \
                           >-- gate g(p) --> F = g*y_A + (1-g)*y_B
   branch_B(VIS) -> y_B   /

   g is supervised by the LOCAL relative error of the two branches, and at test
   time it is PREDICTED from the features, never computed from the target.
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


def conv(ci, co, k=3):
    return nn.Conv2d(ci, co, k, padding=k // 2)


class Branch(nn.Module):
    def __init__(self, C=16):
        super().__init__()
        self.trunk = nn.Sequential(conv(1, C), nn.GELU(), conv(C, C), nn.GELU(),
                                   conv(C, C), nn.GELU())
        self.out = nn.Conv2d(C, 1, 1)

    def forward(self, x):
        f = self.trunk(x)
        return torch.sigmoid(self.out(f)).clamp(1e-3, 1 - 1e-3), f


class Gated(nn.Module):
    def __init__(self, C=16):
        super().__init__()
        self.a = Branch(C)
        self.b = Branch(C)
        self.gate = nn.Sequential(conv(2 * C, C, 1), nn.GELU(), nn.Conv2d(C, 1, 1))

    def forward(self, ir, vs):
        ya, fa = self.a(ir)
        yb, fb = self.b(vs)
        g = torch.sigmoid(self.gate(torch.cat([fa, fb], 1)))
        return ya, yb, g, g * ya + (1 - g) * yb


def get(d, idx):
    return (torch.from_numpy(d["ir"][idx]).unsqueeze(1).to(DEV),
            torch.from_numpy(d["vs"][idx]).unsqueeze(1).to(DEV))


print("[data]", flush=True)
tr = realdata.build_data(4000, H, W, False, 424242)
ev = realdata.build_data(96, H, W, False, 999123)

print("[teacher] training ctx_hp", flush=True)
torch.manual_seed(0)
teacher = FusionNet(kind="ctx_hp", C=12, J=4, d=8, blocks=2, w=5, heads="img").to(DEV)
opt = torch.optim.Adam(teacher.parameters(), lr=2e-3)
rng = np.random.default_rng(0)
t0 = time.time()
teacher.train()
for step in range(600):
    idx = rng.integers(0, 4000, BS)
    ir, vs = get(tr, idx)
    loss = l_fuse(ir, vs, teacher(ir, vs)["img"])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
teacher.eval()
print("  teacher trained in %.0fs" % (time.time() - t0), flush=True)

print("[student] two branches + error gate", flush=True)
torch.manual_seed(1)
net = Gated().to(DEV)
n_a = sum(p.numel() for p in net.a.parameters())
n_b = sum(p.numel() for p in net.b.parameters())
n_g = sum(p.numel() for p in net.gate.parameters())
n_t = sum(p.numel() for p in teacher.parameters())
print("  params  teacher %d   branchA %d   branchB %d   gate %d   student total %d"
      % (n_t, n_a, n_b, n_g, n_a + n_b + n_g), flush=True)

opt = torch.optim.Adam(net.parameters(), lr=2e-3)
rng = np.random.default_rng(1)
t0 = time.time()
net.train()
for step in range(600):
    idx = rng.integers(0, 4000, BS)
    ir, vs = get(tr, idx)
    with torch.no_grad():
        tgt = teacher(ir, vs)["img"]
    ya, yb, g, fused = net(ir, vs)
    ea = blur((ya - tgt) ** 2, 11, 1.5)
    eb = blur((yb - tgt) ** 2, 11, 1.5)
    g_star = (eb / (ea + eb + 1e-8)).clamp(1e-3, 1 - 1e-3)
    l_branch = (ya - tgt).abs().mean() + (yb - tgt).abs().mean()
    l_final = (fused - tgt).abs().mean()
    l_gate = F.binary_cross_entropy(g.clamp(1e-6, 1 - 1e-6), g_star)
    entropy = (-(g * torch.log(g + 1e-8) + (1 - g) * torch.log(1 - g + 1e-8))).mean()
    loss = l_branch + 2.0 * l_final + 0.5 * l_gate + 0.02 * entropy
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
print("  student trained in %.0fs" % (time.time() - t0), flush=True)


def evaluate(mode):
    net.eval()
    teacher.eval()
    outs = []
    gates = []
    with torch.no_grad():
        for i in range(0, 96, BS):
            idx = np.arange(i, min(i + BS, 96))
            ir, vs = get(ev, idx)
            tgt = teacher(ir, vs)["img"]
            ya, yb, g, fused = net(ir, vs)
            if mode == "half":
                f = 0.5 * ya + 0.5 * yb
            elif mode == "oracle":
                ea = blur((ya - tgt) ** 2, 11, 1.5)
                eb = blur((yb - tgt) ** 2, 11, 1.5)
                go = eb / (ea + eb + 1e-8)
                f = go * ya + (1 - go) * yb
                g = go
            elif mode == "a":
                f = ya
            elif mode == "b":
                f = yb
            elif mode == "teacher":
                f = tgt
            else:
                f = fused
            outs.append(f.cpu().numpy()[:, 0])
            gates.append(g.cpu().numpy()[:, 0])
    return np.concatenate(outs), np.concatenate(gates)


fms = [M.FusionMetrics(ev["ir"][i], ev["vs"][i]) for i in range(96)]
print("", flush=True)
print("%-12s %6s %6s %6s %6s %6s %6s" % ("variant", "MI", "NCIE", "Qabf", "Qp", "Qy", "VIF"),
      flush=True)
for mode, tag in (("teacher", "teacher"), ("a", "branchA-IR"), ("b", "branchB-VIS"),
                  ("half", "gate=0.5"), ("pred", "gate=pred"), ("oracle", "gate=oracle")):
    f, g = evaluate(mode)
    vals = {k: [] for k in ("MI", "NCIE", "Qabf", "Qp", "Qy", "VIF")}
    for i in range(96):
        mv = fms[i](f[i])
        for k in vals:
            vals[k].append(mv[k])
    print("%-12s %6.2f %6.3f %6.3f %6.3f %6.3f %6.3f"
          % (tag, *[np.mean(vals[k]) for k in ("MI", "NCIE", "Qabf", "Qp", "Qy", "VIF")]),
          flush=True)
    if mode == "pred":
        print("   gate stats: mean %.3f  spatial sd %.3f  frac<0.2 %.1f%%  frac>0.8 %.1f%%"
              % (g.mean(), g.std(), 100 * (g < 0.2).mean(), 100 * (g > 0.8).mean()),
              flush=True)