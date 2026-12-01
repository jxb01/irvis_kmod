"""What is the cross-attention actually doing?

For every block and every stream we read the softmax weights over the w x w window
and measure four things:

  1. how peaked it is          effective number of attended positions, exp(entropy)
  2. where it points           mean displacement from the window centre, in pixels
  3. whether it is content     cross-image similarity of the attention maps; ~1 means a
     dependent                 fixed learned kernel, not content based selection
  4. whether it points at the  correlation between displacement and the true warp.
     true misalignment         A registration behaviour needs opposite signs in the two
                               streams: one looks forward, the other backward.
"""
import numpy as np
import torch

from data import build_data
from nets import FusionNet
import diffmetrics as D
from bench_fusion import l_fuse, l_flow, l_attn_kl

TORCH = torch
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(kind, J, mis, mode=None, steps=400, seed=0, H=48, W=48):
    torch.manual_seed(seed)
    tr = build_data(6000, H, W, mis, 424242)
    net = FusionNet(kind=kind, C=12, J=J, d=8, blocks=2, w=5, heads="img").to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    rng = np.random.default_rng(seed)
    net.train()
    for _ in range(steps):
        idx = rng.integers(0, 6000, 16)
        ir = torch.from_numpy(tr["ir"][idx]).unsqueeze(1).to(DEV)
        vs = torch.from_numpy(tr["vs"][idx]).unsqueeze(1).to(DEV)
        out = net(ir, vs)
        loss = l_fuse(ir, vs, out["img"])
        if mode is not None:
            dyt = torch.from_numpy(tr["dy"][idx]).unsqueeze(1).to(DEV)
            dxt = torch.from_numpy(tr["dx"][idx]).unsqueeze(1).to(DEV)
            if mode == "mean":
                loss = loss + 0.1 * l_flow(out, dyt, dxt)
            else:
                loss = loss + 0.1 * l_attn_kl(out, dyt, dxt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    return net


def probe(net, mis, H=48, W=48, n=32, seed=123):
    ev = build_data(n, H, W, mis, 999000)
    ir = torch.from_numpy(ev["ir"]).unsqueeze(1).to(DEV)
    vs = torch.from_numpy(ev["vs"]).unsqueeze(1).to(DEV)
    for b in net.blocks:
        b._record = True
        b._rec = []
    with torch.no_grad():
        net(ir, vs)
    w = net.blocks[0].xa.w
    r = w // 2
    kk = w * w
    oi, oj = np.mgrid[0:w, 0:w]
    off_r = (oi - r).ravel().astype(np.float64)
    off_c = (oj - r).ravel().astype(np.float64)
    dy = ev["dy"]
    dx = ev["dx"]
    out = []
    for bi, blk in enumerate(net.blocks):
        for si, stream in enumerate(("IR reads VIS", "VIS reads IR")):
            a = blk._rec[si].cpu().numpy()
            a = np.clip(a, 1e-12, 1.0)
            ent = -(a * np.log(a)).sum(-1)
            eff = np.exp(ent).mean()
            mr = (a * off_r).sum(-1)
            mc = (a * off_c).sum(-1)
            # cross-image similarity of the attention maps (flattened over pixels)
            flat = a.reshape(a.shape[0], -1)
            flat = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-9)
            sim = flat @ flat.T
            m = ~np.eye(sim.shape[0], dtype=bool)
            cross = sim[m].mean()
            center = a[..., r * w + r].mean()
            out.append(dict(
                block=bi, stream=stream, eff=eff, kk=kk,
                disp_r=float(mr.mean()), disp_c=float(mc.mean()),
                disp_r_sd=float(mr.std()), disp_c_sd=float(mc.std()),
                cross=cross, center=center,
                corr_r=(float(np.corrcoef(mr.ravel(), dy.ravel())[0, 1])
                        if dy.std() > 1e-9 else float("nan")),
                corr_c=(float(np.corrcoef(mc.ravel(), dx.ravel())[0, 1])
                        if dx.std() > 1e-9 else float("nan")),
                warp_rms=float(np.sqrt((dy ** 2 + dx ** 2).mean())),
            ))
    for b in net.blocks:
        b._record = False
    return out


for mis, tag in ((False, "aligned"), (True, "misaligned")):
  for mode in (None, "kl"):
    net = train("kmod", 4, mis, mode=mode)
    rows = probe(net, mis)
    print("")
    print("=== %s, attention supervision = %s (true warp rms = %.2f px) ==="
          % (tag, mode, rows[0]["warp_rms"]))
    print("learned temperature exp(logtau) per block:",
          [round(float(torch.exp(b.xa.logtau.detach()).item()), 3) for b in net.blocks])
    print("%-6s %-24s %7s %7s %8s %8s %8s %8s %7s %7s" % (
        "block", "stream", "attn/k", "centre", "disp_row", "disp_col", "sd_row",
        "corr_dy", "corr_dx", "x-img"))
    for rw in rows:
        print("%-6d %-24s %6.1f%% %7.3f %+8.3f %+8.3f %8.3f %+8.3f %+7.3f %7.3f" % (
            rw["block"], rw["stream"], 100.0 * rw["eff"] / rw["kk"], rw["center"],
            rw["disp_r"], rw["disp_c"], rw["disp_r_sd"], rw["corr_r"], rw["corr_c"],
            rw["cross"]))