"""What information does the cross-modal context actually carry?

The context c(p) is an 8-dim vector per pixel.  Two questions:

  redundancy  how much of c is already computable from this stream alone?
              If a linear readout of the 5x5 neighbourhood of h_self explains c as
              well as h_other does, the attention adds nothing the branch cannot
              derive by itself.
  content     how much does c vary across images versus across pixels?  A context
              that is nearly constant across images carries no image-specific
              information at all.

All fits are ridge regressions computed from covariance matrices, so no giant
design matrix is ever formed.
"""
import numpy as np
import torch
import torch.nn.functional as F

from data import build_data
from nets import FusionNet
from bench_fusion import l_fuse

torch.set_num_threads(4)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEV.type == "cuda":
    torch.cuda.set_per_process_memory_fraction(0.30, 0)


def ridge_r2(Xs, Ys, lam=1e-3):
    D, K = Xs[0].shape[1], Ys[0].shape[1]
    sxx = np.zeros((D, D)); sxy = np.zeros((D, K))
    sx = np.zeros(D); sy = np.zeros(K); syy = np.zeros((K, K)); n = 0
    for X, Y in zip(Xs, Ys):
        sxx += X.T @ X; sxy += X.T @ Y; syy += Y.T @ Y
        sx += X.sum(0); sy += Y.sum(0); n += X.shape[0]
    mx, my = sx / n, sy / n
    Cxx = sxx - n * np.outer(mx, mx)
    Cxy = sxy - n * np.outer(mx, my)
    Cyy = syy - n * np.outer(my, my)
    reg = lam * np.trace(Cxx) / D * np.eye(D)
    W = np.linalg.solve(Cxx + reg, Cxy)
    return np.diag(Cxy.T @ W) / (np.diag(Cyy) + 1e-12)


def collect(net, ir, vs, blk_idx=1):
    for b in net.blocks:
        b._dbg_log = []
        b._dbg_on = True
    with torch.no_grad():
        net(ir, vs)
    for b in net.blocks:
        b._dbg_on = False
    blk = net.blocks[blk_idx]
    out = []
    for si, tag in enumerate(("IR reads VIS", "VIS reads IR")):
        h, other, _ = blk._dbg_log[si]
        with torch.no_grad():
            c = blk.xa(h, other)
        out.append((tag, h, other, c))
    return out


def unfold(x, w):
    B, C, H, W = x.shape
    u = F.unfold(x, w, padding=w // 2)
    return u.permute(0, 2, 1).reshape(-1, C * w * w)


torch.manual_seed(0)
tr = build_data(6000, 48, 48, False, 424242)
net = FusionNet(kind="kmod", C=12, J=4, d=8, blocks=2, w=5, heads="img").to(DEV)
opt = torch.optim.Adam(net.parameters(), lr=2e-3)
rng = np.random.default_rng(0)
net.train()
for _ in range(400):
    idx = rng.integers(0, 6000, 16)
    ir = torch.from_numpy(tr["ir"][idx]).unsqueeze(1).to(DEV)
    vs = torch.from_numpy(tr["vs"][idx]).unsqueeze(1).to(DEV)
    loss = l_fuse(ir, vs, net(ir, vs)["img"])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
net.eval()

ev = build_data(64, 48, 48, False, 999000)
ir = torch.from_numpy(ev["ir"]).unsqueeze(1).to(DEV)
vs = torch.from_numpy(ev["vs"]).unsqueeze(1).to(DEV)
cols = collect(net, ir, vs, blk_idx=1)

print("context dim d = 8, window w = 5, block 1")
print("")
for tag, h, other, c in cols:
    cs, os_, ys, ys2 = [], [], [], []
    for i in range(0, 64, 16):
        sl = slice(i, i + 16)
        cs.append(c[sl].permute(0, 2, 3, 1).reshape(-1, c.shape[1]).cpu().double().numpy())
        os_.append(unfold(h[sl], 5).cpu().double().numpy())
        ys.append(unfold(other[sl], 5).cpu().double().numpy())
        ys2.append(other[sl].permute(0, 2, 3, 1).reshape(-1, other.shape[1]).cpu().double().numpy())
    r_self = ridge_r2(os_, cs)
    r_other = ridge_r2(ys, cs)
    r_both = ridge_r2([np.concatenate([a, b], 1) for a, b in zip(os_, ys)], cs)
    r_dec = ridge_r2(cs, ys2)
    print("%s" % tag)
    print("  c explained by this stream alone (5x5)   R2 = %.3f" % r_self.mean())
    print("  c explained by the other stream    (5x5) R2 = %.3f" % r_other.mean())
    print("  c explained by both                (5x5) R2 = %.3f" % r_both.mean())
    print("  other stream centre pixel decoded from c R2 = %.3f" % r_dec.mean())
    cm = c.mean(dim=(0, 2, 3))
    sq = ((c.permute(1, 0, 2, 3).reshape(c.shape[1], -1).std(1)) /
          (c.std() + 1e-9))
    print("  std across images / std over all        = %.3f  (per-dim mean)"
          % float(sq.mean()))
    print("")