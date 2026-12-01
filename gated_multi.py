"""Per-layer gating vs a single output gate.

Each branch keeps its own stream (so every gate still arbitrates between two genuine
modalities), but a gate is computed at every depth.  The arbitration therefore gets
re-evaluated after each transformation, and the head sees all of them:

    f_a^l, f_b^l   features at depth l
    g^l            per-pixel gate at depth l
    u^l = g^l f_a^l + (1-g^l) f_b^l
    F   = head(concat(u^1, u^2, u^3))
"""
import time
import numpy as np
import torch
import torch.nn as nn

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


class Branch(nn.Module):
    def __init__(self):
        super().__init__()
        self.b1 = nn.Sequential(conv(1, C), nn.GELU(), conv(C, C), nn.GELU())
        self.b2 = nn.Sequential(conv(C, C), nn.GELU(), conv(C, C), nn.GELU())
        self.b3 = nn.Sequential(conv(C, C), nn.GELU(), conv(C, C), nn.GELU())

    def forward(self, x):
        f1 = self.b1(x)
        f2 = self.b2(f1)
        f3 = self.b3(f2)
        return [f1, f2, f3]


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(conv(2 * C, C, 1), nn.GELU(), nn.Conv2d(C, 1, 1))

    def forward(self, fa, fb):
        return torch.sigmoid(self.net(torch.cat([fa, fb], 1)))


class MultiGated(nn.Module):
    def __init__(self, per_layer=True):
        super().__init__()
        self.a = Branch()
        self.b = Branch()
        self.per_layer = per_layer
        n = 3 if per_layer else 1
        self.gates = nn.ModuleList([Gate() for _ in range(n)])
        self.head = nn.Sequential(conv(3 * C, C, 1), nn.GELU(), nn.Conv2d(C, 1, 1))

    def forward(self, ir, vs):
        fa = self.a(ir)
        fb = self.b(vs)
        us, gs = [], []
        for l in range(3):
            k = l if self.per_layer else 0
            g = self.gates[k](fa[l], fb[l]) if (self.per_layer or l == 2) else None
            if g is None:
                u = 0.5 * fa[l] + 0.5 * fb[l]
            else:
                u = g * fa[l] + (1 - g) * fb[l]
                gs.append(g)
            us.append(u)
        out = torch.sigmoid(self.head(torch.cat(us, 1))).clamp(1e-3, 1 - 1e-3)
        return out, gs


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

fms = [M.FusionMetrics(ev["ir"][i], ev["vs"][i]) for i in range(96)]


def train_eval(tag, per_layer):
    torch.manual_seed(1)
    net = MultiGated(per_layer=per_layer).to(DEV)
    n = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    rng = np.random.default_rng(1)
    net.train()
    t0 = time.time()
    for step in range(600):
        idx = rng.integers(0, 4000, BS)
        ir, vs = get(tr, idx)
        with torch.no_grad():
            tgt = teacher(ir, vs)["img"]
        out, gs = net(ir, vs)
        loss = (out - tgt).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    outs, gall = [], [[] for _ in range(3)]
    with torch.no_grad():
        for i in range(0, 96, BS):
            idx = np.arange(i, min(i + BS, 96))
            ir, vs = get(ev, idx)
            out, gs = net(ir, vs)
            outs.append(out.cpu().numpy()[:, 0])
            for k, g in enumerate(gs):
                gall[k].append(g.cpu().numpy()[:, 0])
    f = np.concatenate(outs)
    vals = {k: [] for k in ("MI", "NCIE", "Qabf", "Qp", "Qy", "VIF")}
    for i in range(96):
        mv = fms[i](f[i])
        for k in vals:
            vals[k].append(mv[k])
    print("%-16s %6d %6.2f %6.3f %6.3f %6.3f %6.3f %6.3f  %s"
          % (tag, n, *[np.mean(vals[k]) for k in ("MI", "NCIE", "Qabf", "Qp", "Qy", "VIF")],
             "gates: " + " | ".join("sd %.3f ext %.0f%%"
                                    % (gg.std(), 100 * ((gg < 0.2) | (gg > 0.8)).mean())
                                    for gg in [np.concatenate(x) for x in gall if x])),
          flush=True)


print("", flush=True)
print("%-16s %6s %6s %6s %6s %6s %6s %6s"
      % ("arm", "params", "MI", "NCIE", "Qabf", "Qp", "Qy", "VIF"), flush=True)
train_eval("single gate", False)
train_eval("per-layer gate", True)