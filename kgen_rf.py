"""Receptive field of T applications of one 3x3 conv, measured exactly.

Take one spatial unit of the feature map and differentiate it w.r.t. the input.  The
support of that gradient is the receptive field; weights (trained or not) only change
magnitudes, not the support.  So no training is needed.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
DEV = torch.device("cpu")


class Stack(nn.Module):
    def __init__(self, kind, C, T):
        super().__init__()
        self.kind, self.T = kind, T
        self.stem = nn.Conv2d(1, C, 3, padding=1)
        if kind == "depth":
            self.slots = nn.ModuleList([nn.Conv2d(C, C, 3, padding=1) for _ in range(T)])
        else:
            self.slot = nn.Conv2d(C, C, 3, padding=1)

    def forward(self, x):
        h = self.stem(x)
        for t in range(self.T):
            if self.kind == "depth":
                h = h + F.gelu(self.slots[t](h))
            else:
                h = h + F.gelu(self.slot(h))
        return h


def support(kind, T, C=8, n=64):
    torch.manual_seed(0)
    net = Stack(kind, C, T).to(DEV)
    x = torch.rand(n, 1, 64, 64, requires_grad=True)
    h = net(x)
    cy = cx = 32
    y = h[:, :, cy, cx].sum()          # one spatial position, all channels
    y.backward()
    g = x.grad.abs().mean(dim=(0, 1)).numpy()
    yy, xx = np.mgrid[0:64, 0:64]
    d = np.maximum(np.abs(yy - cy), np.abs(xx - cx))
    prof = np.array([g[d == r].max() for r in range(20)])
    thr = prof[0] * 1e-7
    nz = np.where(prof > thr)[0]
    return int(nz.max()) if len(nz) else -1, prof / (prof[0] + 1e-30)


print("%-12s %6s %8s %10s" % ("arm", "T", "theory", "measured"))
for kind in ("static", "depth"):
    for T in (1, 2, 4, 8):
        r, prof = support(kind, T)
        print("%-12s %6d %8d %10d" % (kind, T, T + 1, r + 1))

print("")
print("profile decay for static T=4 (relative to the centre):")
r, prof = support("static", 4)
print("  " + "  ".join("r%d:%.1e" % (i, v) for i, v in enumerate(prof[:10])))