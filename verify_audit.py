"""Spot-check the two load-bearing claims of _audit/AUDIT.md."""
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

d = realdata.build_data(96, H, W, False, 999123)
ir = torch.from_numpy(d["ir"]).unsqueeze(1).to(DEV)
vs = torch.from_numpy(d["vs"]).unsqueeze(1).to(DEV)


def lap(x):
    k = x.new_tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3)
    return F.conv2d(x, k, padding=1)


def wta_lap(a, b):
    return torch.where(lap(a).abs() > lap(b).abs(), a, b)


def wta_var(a, b, k=5):
    def lv(x):
        m = F.avg_pool2d(x, k, 1, k // 2)
        return F.avg_pool2d(x * x, k, 1, k // 2) - m * m
    return torch.where(lv(a) > lv(b), a, b)


print("[1] fusion loss of closed-form operators vs trained models", flush=True)
rows = [("max", torch.maximum(ir, vs)), ("min", torch.minimum(ir, vs)),
        ("mean", 0.5 * (ir + vs)), ("Laplacian WTA", wta_lap(ir, vs)),
        ("variance WTA", wta_var(ir, vs))]
for tag, f in rows:
    print("  %-16s l_fuse = %.5f" % (tag, float(l_fuse(ir, vs, f))), flush=True)

for kind, tag in (("ctx_hp", "teacher ctx_hp"), ("kmod", "kmod4")):
    torch.manual_seed(0)
    net = FusionNet(kind=kind, C=12, J=4, d=8, blocks=2, w=5, heads="img").to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    tr = realdata.build_data(4000, H, W, False, 424242)
    tir = torch.from_numpy(tr["ir"]).unsqueeze(1).to(DEV)
    tvs = torch.from_numpy(tr["vs"]).unsqueeze(1).to(DEV)
    rng = np.random.default_rng(0)
    net.train()
    for _ in range(800):
        idx = rng.integers(0, 4000, BS)
        loss = l_fuse(tir[idx], tvs[idx], net(tir[idx], tvs[idx])["img"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, 96, BS):
            sl = slice(i, min(i + BS, 96))
            f = net(ir[sl], vs[sl])["img"]
            tot += float(l_fuse(ir[sl], vs[sl], f)) * (sl.stop - sl.start)
            n += sl.stop - sl.start
    print("  %-16s l_fuse = %.5f   (params %d)"
          % (tag, tot / n, sum(p.numel() for p in net.parameters())), flush=True)

print("", flush=True)
print("[2] Qabf / Qy of closed-form operators", flush=True)
fms = [M.FusionMetrics(d["ir"][i], d["vs"][i]) for i in range(24)]
cands = [("max", torch.maximum(ir, vs)), ("min", torch.minimum(ir, vs)),
         ("mean", 0.5 * (ir + vs)), ("Laplacian WTA", wta_lap(ir, vs)),
         ("variance WTA", wta_var(ir, vs))]
print("  %-16s %6s %6s %6s %6s %6s" % ("operator", "Qabf", "Qp", "Qy", "MI", "VIF"))
for tag, f in cands:
    a = f.cpu().numpy()[:, 0]
    vals = {k: [] for k in ("Qabf", "Qp", "Qy", "MI", "VIF")}
    for i in range(24):
        mv = fms[i](a[i])
        for k in vals:
            vals[k].append(mv[k])
    print("  %-16s %6.3f %6.3f %6.3f %6.2f %6.3f"
          % (tag, *[np.mean(vals[k]) for k in ("Qabf", "Qp", "Qy", "MI", "VIF")]), flush=True)