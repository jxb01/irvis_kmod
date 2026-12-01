"""Only use the difference: one scalar gate field, no intermediate images.

    F = (a+b)/2  +  g*(a-b)/2  +  lam*(hp_a + hp_b)

g in (-1,1) is the whole decision: -1 trust the visible channel, +1 trust the
infrared one, 0 takes the mean.  No branch produces an image, so there is nothing
to reconstruct and nothing to distil except the final output.

The convex part alone reaches max(a,b) but cannot reach max(grad a, grad b), which is
why the fixed high-pass term stays.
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

torch.set_num_threads(4)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.cuda.set_per_process_memory_fraction(0.45, 0)
H = W = 128
BS = 8
C = 16


def conv(ci, co, k=3):
    return nn.Conv2d(ci, co, k, padding=k // 2)


class DiffGate(nn.Module):
    """input: a, b and their local high-pass energies -> one gate field."""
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
        inp = torch.cat([a, b, hp_a, hp_b, ea, eb], 1)
        g = torch.tanh(self.net(inp))
        base = 0.5 * (a + b) + 0.5 * g * (a - b)
        out = base + self.lam * (hp_a + hp_b)
        return out.clamp(1e-3, 1 - 1e-3), g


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

torch.manual_seed(1)
net = DiffGate().to(DEV)
print("[model] params %d (teacher %d)"
      % (sum(p.numel() for p in net.parameters()),
         sum(p.numel() for p in teacher.parameters())), flush=True)
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
rng = np.random.default_rng(1)
net.train()
t0 = time.time()
for step in range(800):
    idx = rng.integers(0, 4000, BS)
    ir, vs = get(tr, idx)
    with torch.no_grad():
        tgt = teacher(ir, vs)["img"]
    out, g = net(ir, vs)
    loss = (out - tgt).abs().mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
print("[trained] %.0fs  lam=%.3f" % (time.time() - t0, float(net.lam)), flush=True)

fms = [M.FusionMetrics(ev["ir"][i], ev["vs"][i]) for i in range(96)]


def run(kind):
    outs, gs = [], []
    net.eval()
    teacher.eval()
    with torch.no_grad():
        for i in range(0, 96, BS):
            idx = np.arange(i, min(i + BS, 96))
            ir, vs = get(ev, idx)
            if kind == "teacher":
                f = teacher(ir, vs)["img"]
                g = torch.zeros_like(f)
            elif kind == "nogate":
                hp_a = ir - F.avg_pool2d(ir, 5, 1, 2)
                hp_b = vs - F.avg_pool2d(vs, 5, 1, 2)
                f = (0.5 * (ir + vs) + net.lam * (hp_a + hp_b)).clamp(0, 1)
                g = torch.zeros_like(f)
            elif kind == "nohp":
                hp_a = ir - F.avg_pool2d(ir, 5, 1, 2)
                hp_b = vs - F.avg_pool2d(vs, 5, 1, 2)
                _, g = net(ir, vs)
                f = (0.5 * (ir + vs) + 0.5 * g * (ir - vs)).clamp(0, 1)
            elif kind == "mean":
                f = (0.5 * (ir + vs)).clamp(0, 1)
                g = torch.zeros_like(f)
            else:
                f, g = net(ir, vs)
            outs.append(f.cpu().numpy()[:, 0])
            gs.append(g.cpu().numpy()[:, 0])
    return np.concatenate(outs), np.concatenate(gs)


print("", flush=True)
print("%-14s %6s %6s %6s %6s %6s %6s %8s"
      % ("variant", "MI", "NCIE", "Qabf", "Qp", "Qy", "VIF", "gate sd"), flush=True)
for kind, tag in (("teacher", "teacher"), ("mean", "plain mean"),
                  ("nogate", "hp only, g=0"), ("nohp", "gate only, hp=0"),
                  ("full", "full (gate+hp)")):
    f, g = run(kind)
    vals = {k: [] for k in ("MI", "NCIE", "Qabf", "Qp", "Qy", "VIF")}
    for i in range(96):
        mv = fms[i](f[i])
        for k in vals:
            vals[k].append(mv[k])
    print("%-14s %6.2f %6.3f %6.3f %6.3f %6.3f %6.3f %8.3f"
          % (tag, *[np.mean(vals[k]) for k in ("MI", "NCIE", "Qabf", "Qp", "Qy", "VIF")],
             g.std()), flush=True)