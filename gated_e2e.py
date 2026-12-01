"""Does the gate learn by itself from a structural prior, or does it need supervision?""

Same architecture in all arms: two single-modality branches, a per-pixel gate, and
  F = g*y_A + (1-g)*y_B.  Only the supervision level changes.

  e2e_pure   loss = |F - T| only             the gate is trained only through F
  e2e_branch loss = |F - T| + |y_A - T| + |y_B - T|      branches pinned, gate still free
  supervised loss = ... + BCE(g, g*)          g* = local relative error (the previous arm)

A fourth arm makes the gate architecturally decisive (straight-through binary) so the
0.5 collapse is impossible by construction, and asks whether that prior alone helps.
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


class Branch(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(conv(1, C), nn.GELU(), conv(C, C), nn.GELU(),
                                   conv(C, C), nn.GELU())
        self.out = nn.Conv2d(C, 1, 1)

    def forward(self, x):
        f = self.trunk(x)
        return torch.sigmoid(self.out(f)).clamp(1e-3, 1 - 1e-3), f


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = Branch()
        self.b = Branch()
        self.gate = nn.Sequential(conv(2 * C, C, 1), nn.GELU(), nn.Conv2d(C, 1, 1))

    def forward(self, ir, vs, hard=False):
        ya, fa = self.a(ir)
        yb, fb = self.b(vs)
        logit = self.gate(torch.cat([fa, fb], 1))
        if hard:
            g = (logit > 0).float()
            g = g + torch.sigmoid(logit) - torch.sigmoid(logit).detach()   # straight-through
        else:
            g = torch.sigmoid(logit)
        return ya, yb, g, g * ya + (1 - g) * yb


def get(d, idx):
    return (torch.from_numpy(d["ir"][idx]).unsqueeze(1).to(DEV),
            torch.from_numpy(d["vs"][idx]).unsqueeze(1).to(DEV))


print("[data]", flush=True)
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
print("[teacher] ready", flush=True)


def train(mode, steps=600, seed=1):
    torch.manual_seed(seed)
    net = Net().to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    rng = np.random.default_rng(seed)
    net.train()
    for step in range(steps):
        idx = rng.integers(0, 4000, BS)
        ir, vs = get(tr, idx)
        with torch.no_grad():
            tgt = teacher(ir, vs)["img"]
        ya, yb, g, fused = net(ir, vs, hard=(mode == "hard"))
        loss = (fused - tgt).abs().mean()
        if mode in ("e2e_branch", "supervised", "hard"):
            loss = loss + (ya - tgt).abs().mean() + (yb - tgt).abs().mean()
        if mode == "supervised":
            ea = blur((ya - tgt) ** 2, 11, 1.5)
            eb = blur((yb - tgt) ** 2, 11, 1.5)
            g_star = (eb / (ea + eb + 1e-8)).clamp(1e-3, 1 - 1e-3)
            loss = loss + 0.5 * F.binary_cross_entropy(g.clamp(1e-6, 1 - 1e-6), g_star)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    return net


fms = [M.FusionMetrics(ev["ir"][i], ev["vs"][i]) for i in range(96)]
print("", flush=True)
print("%-14s %6s %6s %6s %6s %6s %6s   %s"
      % ("arm", "MI", "NCIE", "Qabf", "Qp", "Qy", "VIF", "gate mean / sd / frac_extreme"),
      flush=True)


def report(tag, net, hard=False):
    outs, gates = [], []
    with torch.no_grad():
        for i in range(0, 96, BS):
            idx = np.arange(i, min(i + BS, 96))
            ir, vs = get(ev, idx)
            ya, yb, g, fused = net(ir, vs, hard=hard)
            outs.append(fused.clamp(0, 1).cpu().numpy()[:, 0])
            gates.append(g.cpu().numpy()[:, 0])
    f = np.concatenate(outs)
    g = np.concatenate(gates)
    vals = {k: [] for k in ("MI", "NCIE", "Qabf", "Qp", "Qy", "VIF")}
    for i in range(96):
        mv = fms[i](f[i])
        for k in vals:
            vals[k].append(mv[k])
    ext = 100 * ((g < 0.2) | (g > 0.8)).mean()
    print("%-14s %6.2f %6.3f %6.3f %6.3f %6.3f %6.3f   %.3f / %.3f / %.0f%%"
          % (tag, *[np.mean(vals[k]) for k in ("MI", "NCIE", "Qabf", "Qp", "Qy", "VIF")],
             g.mean(), g.std(), ext), flush=True)
    return f, g


for mode, tag in (("e2e_pure", "e2e pure"), ("e2e_branch", "e2e + branch"),
                  ("supervised", "gate supervised"), ("hard", "hard gate")):
    t0 = time.time()
    net = train(mode)
    report(tag, net, hard=(mode == "hard"))
    print("   (%.0fs)" % (time.time() - t0), flush=True)

print("", flush=True)
net = train("supervised")
with torch.no_grad():
    for i in range(0, 96, BS):
        idx = np.arange(i, min(i + BS, 96))
        ir, vs = get(ev, idx)
        ya, yb, g, fused = net(ir, vs)
        break
print("reference: gate=0.5 on the supervised net (ablation) ->", flush=True)
outs = []
with torch.no_grad():
    for i in range(0, 96, BS):
        idx = np.arange(i, min(i + BS, 96))
        ir, vs = get(ev, idx)
        ya, yb, g, fused = net(ir, vs)
        outs.append((0.5 * ya + 0.5 * yb).clamp(0, 1).cpu().numpy()[:, 0])
f = np.concatenate(outs)
vals = {k: [] for k in ("MI", "NCIE", "Qabf", "Qp", "Qy", "VIF")}
for i in range(96):
    mv = fms[i](f[i])
    for k in vals:
        vals[k].append(mv[k])
print("%-14s %6.2f %6.3f %6.3f %6.3f %6.3f %6.3f"
      % ("gate=0.5", *[np.mean(vals[k]) for k in ("MI", "NCIE", "Qabf", "Qp", "Qy", "VIF")]),
      flush=True)