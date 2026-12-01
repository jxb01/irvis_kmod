"""Do the attention path and the convolution path fight each other?

Inside a kmod block the pre-activation is additive:

    y = base(h) + sum_j c_j * dyn_j(h)      with  c = wc(xa(h, other))

so the gradient w.r.t. the block input h splits exactly into

    dL/dh = [through base, dyn]  +  [through xa, wc]  = conv path + attention path

Both terms live in the same space, so their cosine is well defined; a negative
value means the two paths want to move the same features apart.  (A cosine between
the two parameter *groups* is not defined: they have different dimensions.)

Also reported: the cosine between the base-conv output and the modulation output,
i.e. whether the modulation adds something distinct or merely cancels the conv.
"""
import numpy as np
import torch

from data import build_data
from nets import FusionNet
from bench_fusion import l_fuse

torch.set_num_threads(4)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEV.type == "cuda":
    torch.cuda.set_per_process_memory_fraction(0.30, 0)


def cos(a, b):
    a = a.reshape(-1).double()
    b = b.reshape(-1).double()
    return float(a @ b / (a.norm() * b.norm() + 1e-12))


def probe(net, ir, vs):
    net.eval()
    for p in net.parameters():
        p.grad = None
    for b in net.blocks:
        b._dbg_log = []
        b._dbg_on = True
    out = net(ir, vs)
    loss = l_fuse(ir, vs, out["img"])
    loss.backward(retain_graph=True)
    rows = []
    for bi, b in enumerate(net.blocks):
        for si, tag in enumerate(("IR reads VIS", "VIS reads IR")):
            h, other, y = b._dbg_log[si]
            gy = y.grad
            yc = b.y_of(h, other, path="conv")
            ya = b.y_of(h, other, path="attn")
            gc_h = torch.autograd.grad(yc, h, grad_outputs=gy, retain_graph=True)[0]
            ga_h = torch.autograd.grad(ya, h, grad_outputs=gy, retain_graph=True)[0]
            tot = torch.autograd.grad(y, h, grad_outputs=gy, retain_graph=True)[0]
            with torch.no_grad():
                ybase = b.base(h)
                ymod = y.detach() - ybase
            rows.append(dict(block=bi, stream=tag,
                             cos=cos(ga_h, gc_h),
                             na=float(ga_h.norm()), nc=float(gc_h.norm()),
                             check=cos(ga_h + gc_h, tot),
                             out_cos=cos(ybase, ymod),
                             nbase=float(ybase.norm()), nmod=float(ymod.norm())))
    for b in net.blocks:
        b._dbg_on = False
    return rows


def train(kind, J, mis, steps, seed=0, H=48, W=48):
    torch.manual_seed(seed)
    tr = build_data(6000, H, W, mis, 424242)
    net = FusionNet(kind=kind, C=12, J=J, d=8, blocks=2, w=5, heads="img").to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    rng = np.random.default_rng(seed)
    ev = build_data(32, H, W, mis, 999000)
    ir_ev = torch.from_numpy(ev["ir"]).unsqueeze(1).to(DEV)
    vs_ev = torch.from_numpy(ev["vs"]).unsqueeze(1).to(DEV)
    net.train()
    out_rows = []
    for step in range(1, steps + 1):
        idx = rng.integers(0, 6000, 16)
        ir = torch.from_numpy(tr["ir"][idx]).unsqueeze(1).to(DEV)
        vs = torch.from_numpy(tr["vs"][idx]).unsqueeze(1).to(DEV)
        loss = l_fuse(ir, vs, net(ir, vs)["img"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (50, 150, 400):
            rows = probe(net, ir_ev, vs_ev)
            out_rows.append((step, rows))
            net.train()
    return out_rows


for mis, ctag in ((False, "aligned"), (True, "misaligned")):
    rows = train("kmod", 4, mis, 400)
    print("")
    print("=== %s / kernel modulation J=4 ===" % ctag)
    for step, rr in rows:
        print(" step %3d" % step)
        for q in rr:
            msg = ("   block %d %-13s  grad-path cos = %+.3f   |attn path|=%.3g  |conv path|=%.3g"
                   "   (check %.3f)   output cos(base, modulation) = %+.3f   |mod|/|base| = %.2f")
            print(msg % (q["block"], q["stream"], q["cos"], q["na"], q["nc"],
                         q["check"], q["out_cos"], q["nmod"] / (q["nbase"] + 1e-12)))