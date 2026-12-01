"""Isolate per-arm step time and check for numerical blow-ups."""
import time
import numpy as np
import torch
import torch.nn.functional as F
from data import build_data
from nets import FusionNet, n_params

torch.set_num_threads(6)
H = W = 48
bs = 24
d = build_data(512, H, W, True, 7)
b = {k: torch.from_numpy(d[k][:bs]).unsqueeze(1) for k in ("ir", "vs", "tex", "mask", "lit")}

ARMS = [
    ("static",   dict(kind="static", C=16)),
    ("film",     dict(kind="film",   C=16)),
    ("xattn",    dict(kind="xattn",  C=16)),
    ("kmod1",    dict(kind="kmod",   C=16, J=1)),
    ("kmod4",    dict(kind="kmod",   C=16, J=4)),
    ("kmod4c",   dict(kind="kmodc",  C=16, J=4)),
    ("warp",     dict(kind="warp",   C=16)),
    ("static35", dict(kind="static", C=35)),
]
print("%-10s %8s %8s %10s %10s %10s" % ("arm", "params", "ms/step", "l_det", "l_mask", "|grad|"))
for name, spec in ARMS:
    torch.manual_seed(0)
    net = FusionNet(d=8, blocks=3, w=7, inp="both", **spec)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(3):
        pt, pm = net(b["ir"], b["vs"])
        w = b["lit"]
        loss = (((pt - b["tex"]) ** 2) * w).sum() / w.sum() + F.binary_cross_entropy_with_logits(pm, b["mask"])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    t0 = time.time()
    for _ in range(5):
        pt, pm = net(b["ir"], b["vs"])
        w = b["lit"]
        loss = (((pt - b["tex"]) ** 2) * w).sum() / w.sum() + F.binary_cross_entropy_with_logits(pm, b["mask"])
        l_det = ((((pt - b["tex"]) ** 2) * w).sum() / w.sum()).item()
        l_msk = F.binary_cross_entropy_with_logits(pm, b["mask"]).item()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    ms = (time.time() - t0) / 5 * 1000
    gn = float(torch.sqrt(sum((p.grad ** 2).sum() for p in net.parameters() if p.grad is not None)))
    print("%-10s %8d %8.1f %10.4f %10.4f %10.3g" % (name, n_params(net), ms, l_det, l_msk, gn))