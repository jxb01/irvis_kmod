"""IR/VIS fusion: backbone mechanism x head layout, scored with MI/NCIE/Qabf/Qp/Qy/VIF.

Two objectives:

    image  L_fuse = |F - max(IR,VIS)|_1 + |grad F - max(grad IR, grad VIS)|_1
    metric L_met  = -metric_score(IR, VIS, F)          (differentiable surrogate)

Head layouts compared:

    fuse      one head, image loss only            (baseline)
    met       one head, metric loss only
    both-1    ONE head, both losses                <- the objectives fight
    two       TWO heads off one trunk, one loss each <- the proposal

`cos` is the cosine between the image-loss and metric-loss gradients on the shared
trunk, sampled during training.  Negative means the two objectives pull in
opposite directions, which is exactly the thing the two-head design is meant to
remove.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from data import build_data
from nets import FusionNet, n_params, trunk_params
import diffmetrics as D
from metrics import FusionMetrics

CFG = dict(H=48, W=48, d=8, blocks=2, w=5, bs=16, steps=400, lr=2e-3,
           n_train=6000, n_eval=64)
W_FUSE = 1.0
W_MET = 0.1
W_FLOW = 0.1

ARMS = {
    "static_fuse":  dict(kind="static", heads="img", loss="fuse"),
    "static_met":   dict(kind="static", heads="met", loss="met"),
    "static_both1": dict(kind="static", heads="img", loss="both"),
    "static_two":   dict(kind="static", heads="two", loss="both"),
    "kmod4_fuse":   dict(kind="kmod", J=4, heads="img", loss="fuse"),
    "kmod4_both1":  dict(kind="kmod", J=4, heads="img", loss="both"),
    "kmod4_two":    dict(kind="kmod", J=4, heads="two", loss="both"),
    "xattn_two":    dict(kind="xattn", heads="two", loss="both"),
    "base_fuse":    dict(kind="static", heads="img", loss="fuse"),
    "kmod4f":       dict(kind="kmod", J=4, heads="img", loss="fuse"),
    "kmod4nl":      dict(kind="kmod_nl", J=4, heads="img", loss="fuse"),
    "kmod4sm":      dict(kind="kmod_sm", J=4, heads="img", loss="fuse"),
    "kmod4x":       dict(kind="kmod_cross", J=4, heads="img", loss="fuse"),
    "kmod4flow":    dict(kind="kmod", J=4, heads="img", loss="fuse_flow"),
    "kmod4flow2":   dict(kind="kmod", J=4, heads="img", loss="fuse_flow", wflow=0.5),
    "kmod4kl":      dict(kind="kmod", J=4, heads="img", loss="fuse_kl", wflow=0.1),
    "kmod4kl3":     dict(kind="kmod", J=4, heads="img", loss="fuse_kl", wflow=0.3),
    "kmod4o":       dict(kind="kmod", J=4, heads="img", loss="fuse_orth", wflow=0.1),
    "kmod4o5":      dict(kind="kmod", J=4, heads="img", loss="fuse_orth", wflow=0.5),
    "kmod4o2":      dict(kind="kmod", J=4, heads="img", loss="fuse_orth", wflow=2.0),
    "post2":        dict(kind="static", heads="img", loss="fuse", post=2),
    "post4":        dict(kind="static", heads="img", loss="fuse", post=4),
    "post8":        dict(kind="static", heads="img", loss="fuse", post=8),
    "kmod_pool":    dict(kind="kmod_pool", J=4, heads="img", loss="fuse"),
    "ctx_hp":       dict(kind="ctx_hp", J=4, heads="img", loss="fuse"),
    "ctx_fix":      dict(kind="ctx_fix", J=4, heads="img", loss="fuse"),
    "base3":  dict(kind="static", C=12, blocks=3, heads="img", loss="fuse"),
    "hp0":    dict(kind="ctx_hp", C=12, blocks=3, layers=(0,), heads="img", loss="fuse"),
    "hp1":    dict(kind="ctx_hp", C=12, blocks=3, layers=(1,), heads="img", loss="fuse"),
    "hp2":    dict(kind="ctx_hp", C=12, blocks=3, layers=(2,), heads="img", loss="fuse"),
    "hpA":    dict(kind="ctx_hp", C=12, blocks=3, layers=(0, 1, 2), heads="img", loss="fuse"),
    "km0":    dict(kind="kmod", C=12, blocks=3, J=4, layers=(0,), heads="img", loss="fuse"),
    "km1":    dict(kind="kmod", C=12, blocks=3, J=4, layers=(1,), heads="img", loss="fuse"),
    "km2":    dict(kind="kmod", C=12, blocks=3, J=4, layers=(2,), heads="img", loss="fuse"),
    "kmA":    dict(kind="kmod", C=12, blocks=3, J=4, layers=(0, 1, 2), heads="img", loss="fuse"),
    "xattn":    dict(kind="xattn", C=12, heads="img", loss="fuse"),
    "sa_dual":  dict(kind="xattn", C=12, heads="img", loss="fuse", selfattn=True),
    "sa_early": dict(kind="xattn", C=12, heads="img", loss="fuse", selfattn=True, fuse="early"),
}
ARMS_ORDER = list(ARMS)
COND_SPEC = dict(aligned=dict(mis=False, orc=False),
                 misaligned=dict(mis=True, orc=False),
                 oracle=dict(mis=True, orc=True))
CONDS = list(COND_SPEC)
METRIC_NAMES = ["MI", "NCIE", "Qabf", "Qp", "Qy", "VIF"]

_KX = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0


def gmag(x):
    kx = _KX.to(x.device).view(1, 1, 3, 3)
    ky = _KX.t().to(x.device).view(1, 1, 3, 3)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


def l_fuse(ir, vis, f):
    t = torch.maximum(ir, vis)
    return (f - t).abs().mean() + (gmag(f) - torch.maximum(gmag(ir), gmag(vis))).abs().mean()


def get_batch(d, idx, dev):
    return {k: torch.from_numpy(d[k][idx]).unsqueeze(1).to(dev)
            for k in ("ir", "vs", "dy", "dx")}


def l_flow(out, dy, dx):
    """Supervise the attended displacement with the true warp field.\n\n    The IR stream reads VIS, so to see the scene point at p it must look at\n    p + d(p); the VIS stream reads IR and must look at p - d(p).  Hence the\n    opposite signs below.\n    """
    tot = 0.0
    n = 0
    for dd in out["disp"]:
        if len(dd) != 2:
            continue
        (r_i, c_i), (r_v, c_v) = dd
        tot = tot + (r_i - dy).abs().mean() + (c_i - dx).abs().mean()
        tot = tot + (r_v + dy).abs().mean() + (c_v + dx).abs().mean()
        n += 1
    return tot / max(n, 1)


def build_net(arm, cfg, dev):
    s = ARMS[arm]
    return FusionNet(kind=s["kind"], C=s.get("C", 12), J=s.get("J", 4), d=cfg["d"],
                     blocks=s.get("blocks", cfg["blocks"]), w=cfg["w"],
                     inp=s.get("inp", "both"), heads=s["heads"],
                     post=s.get("post", 0),
                     ctx_layers=s.get("layers"), fuse=s.get("fuse", "dual"),
                     selfattn=s.get("selfattn", False)).to(dev)


def eval_heads(net, edata, fms, dev):
    n = edata["ir"].shape[0]
    keys = ["img", "met"] if net.heads == "two" else ["img"]
    acc = {k: [] for k in keys}
    net.eval()
    with torch.no_grad():
        for i in range(0, n, 16):
            idx = np.arange(i, min(i + 16, n))
            b = get_batch(edata, idx, dev)
            out = net(b["ir"], b["vs"])
            for k in keys:
                acc[k].append(out[k].cpu().numpy()[:, 0])
    res = {}
    for k in keys:
        imgs = np.concatenate(acc[k], axis=0)
        vals = {m: [] for m in METRIC_NAMES}
        for i in range(n):
            mv = fms[i](imgs[i])
            for m in METRIC_NAMES:
                vals[m].append(mv[m])
        res[k] = {m: float(np.mean(vals[m])) for m in METRIC_NAMES}
    return res


def l_attn_kl(out, dy, dx, sigma=0.5):
    """KL between the attention map and a peaked target at the true offset.\\n\\n    Supervising only the MEAN displacement is degenerate: a uniform distribution\\n    has zero mean offset, which is exactly the target when the images are aligned,\\n    so the loss is minimised by erasing selection altogether.  Matching the whole\\n    distribution removes that solution: the target is a Gaussian of width sigma\\n    around the true offset, so it is both peaked and in the right place.\\n    """
    tot = 0.0
    n = 0
    for pair in out["attn"]:
        if len(pair) != 2:
            continue
        for a, sgn in ((pair[0], 1.0), (pair[1], -1.0)):
            B, P, kk = a.shape
            H, W = dy.shape[2], dy.shape[3]
            w = int(round(kk ** 0.5))
            p = w // 2
            idx = torch.arange(kk, device=a.device, dtype=a.dtype)
            oi = (idx // w) - p
            oj = (idx % w) - p
            tr = (sgn * dy).reshape(B, P)
            tc = (sgn * dx).reshape(B, P)
            d2 = ((oi[None, None, :] - tr[:, :, None]) ** 2
                  + (oj[None, None, :] - tc[:, :, None]) ** 2)
            t = torch.softmax(-d2 / (2.0 * sigma * sigma), dim=-1)
            tot = tot + (a * (torch.log(a + 1e-9) - torch.log(t + 1e-9))).sum(-1).mean()
            n += 1
    return tot / max(n, 1)


def l_orth(out):
    """|cos| between the base-conv output and the modulation output.\n\n    Measured on a trained kmod block it sits at +0.70..+0.88: the "dynamic kernel"\n    mostly reproduces what the static convolution already produced.  Penalising\n    this forces the modulation to add something new instead of a copy.\n    """
    tot = 0.0
    n = 0
    for pair in out["mod"]:
        if len(pair) != 2:
            continue
        for yb, ym in pair:
            c = (yb * ym).sum() / (yb.norm() * ym.norm() + 1e-8)
            tot = tot + c.abs()
            n += 1
    return tot / max(n, 1)


def eval_modcos(net, edata, dev):
    idx = np.arange(min(32, edata["ir"].shape[0]))
    b = get_batch(edata, idx, dev)
    net.eval()
    with torch.no_grad():
        out = net(b["ir"], b["vs"])
    vals = []
    for pair in out["mod"]:
        for yb, ym in pair:
            vals.append(abs(float((yb * ym).sum() / (yb.norm() * ym.norm() + 1e-8))))
    return float(np.mean(vals)) if vals else float("nan")


def train_one(arm, cond, seed, cfg, data, edata, fms, dev):
    s = ARMS[arm]
    torch.manual_seed(1000 * seed + 17 * CONDS.index(cond) + ARMS_ORDER.index(arm))
    net = build_net(arm, cfg, dev)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    rng = np.random.default_rng(7919 * seed + 13 * CONDS.index(cond))
    N = data["ir"].shape[0]
    tp = trunk_params(net)
    cos_log = []
    net.train()
    t0 = time.time()
    for step in range(cfg["steps"]):
        idx = rng.integers(0, N, cfg["bs"])
        b = get_batch(data, idx, dev)
        out = net(b["ir"], b["vs"])
        l_f = l_fuse(b["ir"], b["vs"], out["img"])
        l_m = -D.metric_score_norm(b["ir"], b["vs"], out["met"])
        wf = s.get("wflow", W_FLOW)
        if s["loss"] == "fuse":
            total = W_FUSE * l_f
        elif s["loss"] == "met":
            total = W_MET * l_m
        elif s["loss"] == "fuse_flow":
            total = W_FUSE * l_f + wf * l_flow(out, b["dy"], b["dx"])
        elif s["loss"] == "fuse_kl":
            total = W_FUSE * l_f + wf * l_attn_kl(out, b["dy"], b["dx"])
        elif s["loss"] == "fuse_orth":
            total = W_FUSE * l_f + wf * l_orth(out)
        else:
            total = W_FUSE * l_f + W_MET * l_m
        if s["loss"] == "both" and step % 10 == 0:
            g1 = torch.autograd.grad(W_FUSE * l_f, tp, retain_graph=True,
                                     allow_unused=True)
            g2 = torch.autograd.grad(W_MET * l_m, tp, retain_graph=True,
                                     allow_unused=True)
            v1 = torch.cat([g.reshape(-1) for g in g1 if g is not None])
            v2 = torch.cat([g.reshape(-1) for g in g2 if g is not None])
            cos_log.append(float(v1 @ v2 / (v1.norm() * v2.norm() + 1e-12)))
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
    dt = time.time() - t0
    res = eval_heads(net, edata, fms, dev)
    return res, dict(sec=round(dt, 1), params=n_params(net), modcos=eval_modcos(net, edata, dev),
                     cos=float(np.mean(cos_log)) if cos_log else float("nan"),
                     cos_min=float(np.min(cos_log)) if cos_log else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS_ORDER))
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--neval", type=int, default=0)
    ap.add_argument("--ntrain", type=int, default=0)
    ap.add_argument("--data", default="synth", choices=["synth", "real"])
    ap.add_argument("--size", type=int, default=0)
    ap.add_argument("--bs", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--vram", type=float, default=0.30,
                    help="fraction of VRAM the allocator may take")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="fusion_results.json")
    args = ap.parse_args()

    cfg = dict(CFG)
    for k, v in (("steps", args.steps), ("n_eval", args.neval),
                 ("n_train", args.ntrain), ("bs", args.bs)):
        if v:
            cfg[k] = v
    if args.data == "real":
        import realdata
        bd = realdata.build_data
        realdata.prepare()
        cfg["H"] = cfg["W"] = args.size or 128
        cfg["n_train"] = min(cfg["n_train"], 4000)
    else:
        bd = build_data
        if args.size:
            cfg["H"] = cfg["W"] = args.size
    print("[data] %s  %dx%d" % (args.data, cfg["H"], cfg["W"]))
    torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.vram, 0)
        print("[gpu] %s  allocator capped at %.0f%% of %.0f MiB" % (
            torch.cuda.get_device_name(0), args.vram * 100,
            torch.cuda.get_device_properties(0).total_memory / 2 ** 20))
    print("[dev] %s threads=%d" % (dev, torch.get_num_threads()))

    arms = [a for a in args.arms.split(",") if a]
    conds = [c for c in args.conds.split(",") if c]
    seeds = [int(x) for x in args.seeds.split(",") if x]

    data, edata, fms = {}, {}, {}
    for ci, cond in enumerate(conds):
        sp = COND_SPEC[cond]
        t0 = time.time()
        data[cond] = bd(cfg["n_train"], cfg["H"], cfg["W"], sp["mis"],
                        424242 + 17 * ci, sp["orc"])
        edata[cond] = bd(cfg["n_eval"], cfg["H"], cfg["W"], sp["mis"],
                         999000 + 17 * ci, sp["orc"])
        fms[cond] = [FusionMetrics(edata[cond]["ir"][i], edata[cond]["vs"][i])
                     for i in range(cfg["n_eval"])]
        print("[data] %-11s %5.1fs" % (cond, time.time() - t0), flush=True)

    rows = []
    for cond in conds:
        for arm in arms:
            for sd in seeds:
                res, info = train_one(arm, cond, sd, cfg, data[cond], edata[cond],
                                      fms[cond], dev)
                for head, mv in res.items():
                    bad = not all(np.isfinite(mv[m]) for m in METRIC_NAMES)
                    row = dict(arm=arm, cond=cond, seed=sd, head=head, failed=bad,
                               **mv, **info)
                    rows.append(row)
                    print("[run] %-11s %-17s s=%d %-3s MI=%.2f NCIE=%.3f Qabf=%.3f"
                          " Qp=%.3f Qy=%.3f VIF=%.3f cos=%+.2f %4.1fs"
                          % (cond, arm, sd, head, mv["MI"], mv["NCIE"], mv["Qabf"],
                             mv["Qp"], mv["Qy"], mv["VIF"], info["cos"], info["sec"])
                          + ("  <-- diverged" if bad else ""),
                          flush=True)
                with open(args.out, "w", encoding="utf-8") as f:
                    json.dump(rows, f, indent=1)

    print("")
    print("| arm | head | cond | MI | NCIE | Qabf | Qp | Qy | VIF | params | modcos |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in arms:
        for cond in conds:
            sel = [r for r in rows if r["arm"] == arm and r["cond"] == cond]
            for head in sorted({r["head"] for r in sel}):
                s2 = [r for r in sel if r["head"] == head and not r.get("failed")]
                if not s2:
                    continue
                m = {k: np.mean([r[k] for r in s2]) for k in METRIC_NAMES}
                mc = s2[0].get("modcos", float("nan"))
                print("| %s | %s | %s | %.2f | %.3f | %.3f | %.3f | %.3f | %.3f | %d | %s |"
                      % (arm, head, cond, m["MI"], m["NCIE"], m["Qabf"], m["Qp"],
                         m["Qy"], m["VIF"], s2[0]["params"],
                         ("%.2f" % mc) if mc == mc else "-"))


if __name__ == "__main__":
    main()