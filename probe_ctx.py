"""Does the learned displacement actually follow the injected misregistration?

Three measurements on a trained ctx_fix model, misaligned data:

  1. correlation of the learned displacement with the true warp field, per block
     and per stream.  The IR stream reads VIS at p + d, the VIS stream reads IR at
     p - d, so a working mechanism must show OPPOSITE signs in the two streams.
  2. magnitude, against the true warp rms.
  3. causal ablation: after training, zero the displacement (or the high-pass term)
     at inference only.  A decoration would cost nothing.
"""
import numpy as np
import torch

from data import build_data
from nets import FusionNet
from bench_fusion import l_fuse
import metrics as M

torch.set_num_threads(4)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEV.type == "cuda":
    torch.cuda.set_per_process_memory_fraction(0.30, 0)


def train(seed=0, steps=400, kind="ctx_fix", mis=True, H=48, W=48):
    torch.manual_seed(seed)
    tr = build_data(6000, H, W, mis, 424242)
    net = FusionNet(kind=kind, C=12, J=4, d=8, blocks=2, w=5, heads="img").to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    rng = np.random.default_rng(seed)
    net.train()
    for _ in range(steps):
        idx = rng.integers(0, 6000, 16)
        ir = torch.from_numpy(tr["ir"][idx]).unsqueeze(1).to(DEV)
        vs = torch.from_numpy(tr["vs"][idx]).unsqueeze(1).to(DEV)
        loss = l_fuse(ir, vs, net(ir, vs)["img"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    return net


def corr(a, b):
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    if a.std() < 1e-9 or b.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def mi_score(net, ev):
    ir = torch.from_numpy(ev["ir"]).unsqueeze(1).to(DEV)
    vs = torch.from_numpy(ev["vs"]).unsqueeze(1).to(DEV)
    with torch.no_grad():
        f = net(ir, vs)["img"].cpu().numpy()[:, 0]
    return float(np.mean([M.mi(np.clip(f[i], 0, 1), np.clip(ev["ir"][i], 0, 1))
                          + M.mi(np.clip(f[i], 0, 1), np.clip(ev["vs"][i], 0, 1))
                          for i in range(f.shape[0])]))


ev = build_data(48, 48, 48, True, 999001)
print("true warp rms = %.2f px" % np.sqrt((ev["dy"] ** 2 + ev["dx"] ** 2).mean()))
print("")
for seed in (0, 1):
    net = train(seed)
    ir = torch.from_numpy(ev["ir"]).unsqueeze(1).to(DEV)
    vs = torch.from_numpy(ev["vs"]).unsqueeze(1).to(DEV)
    with torch.no_grad():
        out = net(ir, vs)
    print("seed %d" % seed)
    for bi, pair in enumerate(out["dv"]):
        for si, tag in enumerate(("IR reads VIS", "VIS reads IR")):
            dv = pair[si].cpu().numpy()
            dr, dc = dv[:, 0], dv[:, 1]
            sign = 1.0 if si == 0 else -1.0
            print("  block %d %-13s  |d|=%.2f px  corr(dy)=%+.3f  corr(dx)=%+.3f"
                  "   (expected sign %+d)"
                  % (bi, tag, np.abs(dv).mean(),
                     corr(dr, sign * ev["dy"]), corr(dc, sign * ev["dx"]), int(sign)))
    base = mi_score(net, ev)
    for b in net.blocks:
        b._zero_dv = True
    no_dv = mi_score(net, ev)
    for b in net.blocks:
        b._zero_dv = False
        b._zero_hp = True
    no_hp = mi_score(net, ev)
    for b in net.blocks:
        b._zero_hp = False
    print("  ablation MI  full=%.3f   displacement zeroed=%.3f (%+.3f)"
          "   high-pass zeroed=%.3f (%+.3f)"
          % (base, no_dv, no_dv - base, no_hp, no_hp - base))
    print("")