"""Run the IR/VIS cross-modal kernel-modulation arms.

Everything is paired: within one (condition, seed) every arm sees the identical
batch sequence, so differences are not sampling noise.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from data import build_data
from nets import FusionNet, n_params

CFG = dict(H=32, W=32, d=8, blocks=2, w=5, bs=32, steps=200, lr=3e-3,
           n_train=8000, n_eval=768)

ARMS = {
    "ir_only":  dict(kind="static", C=12, inp="ir"),
    "vis_only": dict(kind="static", C=12, inp="vs"),
    "static":   dict(kind="static", C=12, inp="both"),
    "static26": dict(kind="static", C=26, inp="both"),
    "xattn":    dict(kind="xattn",  C=12, inp="both"),
    "film":     dict(kind="film",   C=12, inp="both"),
    "kmod4":    dict(kind="kmod",   C=12, J=4, inp="both"),
    "kmod4c":   dict(kind="kmodc",  C=12, J=4, inp="both"),
    "warp":     dict(kind="warp",   C=12, inp="both"),
}
ARMS_ORDER = list(ARMS.keys())
COND_SPEC = dict(aligned=dict(mis=False, orc=False),
                 misaligned=dict(mis=True, orc=False),
                 oracle=dict(mis=True, orc=True))
CONDS = list(COND_SPEC)


def r2(pred, tgt):
    p = pred.flatten().double()
    t = tgt.flatten().double()
    ss_res = ((p - t) ** 2).mean()
    ss_tot = ((t - t.mean()) ** 2).mean()
    return float(1.0 - ss_res / (ss_tot + 1e-12))


def get_batch(d, idx, dev):
    return {k: torch.from_numpy(d[k][idx]).unsqueeze(1).to(dev)
            for k in ("ir", "vs", "tex", "mask", "lit")}


def build_net(arm, cfg, dev):
    s = ARMS[arm]
    return FusionNet(kind=s["kind"], C=s["C"], J=s.get("J", 4), d=cfg["d"],
                     blocks=cfg["blocks"], w=cfg["w"], inp=s["inp"]).to(dev)


def diagnostics(net, eval_data, dev):
    idx = np.arange(min(64, eval_data["ir"].shape[0]))
    b = get_batch(eval_data, idx, dev)
    net.eval()
    with torch.no_grad():
        net(b["ir"], b["vs"])
    out = {}
    cos = [blk.dbg["co"] for blk in net.blocks if "co" in blk.dbg]
    if cos:
        cv, mag, ratio = [], [], []
        for co in cos:
            mu = co.abs().mean().item()
            cv.append(co.std().item() / (mu + 1e-6))
            mag.append(mu)
        out["coef_abs"] = float(np.mean(mag))
        out["coef_cv"] = float(np.mean(cv))
    fs = [blk.dbg["flow"] for blk in net.blocks if "flow" in blk.dbg]
    if fs:
        out["flow_abs_px"] = float(np.mean([f.abs().mean().item() for f in fs]))
    gs = [blk.dbg["gamma_std"] for blk in net.blocks if "gamma_std" in blk.dbg]
    if gs:
        out["gamma_std"] = float(np.mean([g.item() for g in gs]))
    return out


def evaluate(net, d, dev):
    net.eval()
    N = d["ir"].shape[0]
    pts, pms = [], []
    with torch.no_grad():
        for i in range(0, N, 256):
            idx = np.arange(i, min(i + 256, N))
            b = get_batch(d, idx, dev)
            pt, pm = net(b["ir"], b["vs"])
            pts.append(pt.cpu())
            pms.append(pm.cpu())
    pt = torch.cat(pts)
    pm = torch.cat(pms)
    T = torch.from_numpy(d["tex"]).unsqueeze(1)
    M = torch.from_numpy(d["mask"]).unsqueeze(1)
    L = torch.from_numpy(d["lit"]).unsqueeze(1)
    bright = L > 0.5
    dark = L < 0.2
    res = {}
    res["r2_lit"] = r2(pt[bright], T[bright])
    res["r2_all"] = r2(pt, T)
    pb = (pm > 0.0)
    mb = (M > 0.5)
    res["iou"] = float(((pb & mb).sum().item()) / max((pb | mb).sum().item(), 1))
    dobj = mb & dark
    res["rec_dark"] = float(((pb & dobj).sum().item()) / max(dobj.sum().item(), 1))
    res["rmse_lit"] = float(torch.sqrt(((pt[bright] - T[bright]) ** 2).mean()).item())
    res["n_dark_obj_px"] = int(dobj.sum().item())
    return res


def train_one(arm, cond, seed, cfg, data, eval_data, dev, steps=None):
    steps = steps or cfg["steps"]
    a_idx = ARMS_ORDER.index(arm)
    c_idx = CONDS.index(cond)
    torch.manual_seed(100000 * seed + 1000 * c_idx + a_idx)
    net = build_net(arm, cfg, dev)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    rng = np.random.default_rng(7919 * seed + 13 * c_idx)
    N = data["ir"].shape[0]
    net.train()
    t0 = time.time()
    for step in range(steps):
        idx = rng.integers(0, N, cfg["bs"])
        b = get_batch(data, idx, dev)
        pt, pm = net(b["ir"], b["vs"])
        w = b["lit"]
        l_det = (((pt - b["tex"]) ** 2) * w).sum() / w.sum()
        l_mask = F.binary_cross_entropy_with_logits(pm, b["mask"])
        loss = l_det + l_mask
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    dt = time.time() - t0
    m = evaluate(net, eval_data, dev)
    m.update(diagnostics(net, eval_data, dev))
    m["params"] = n_params(net)
    m["sec"] = round(dt, 1)
    m["loss_final"] = float(loss.item())
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS_ORDER))
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--ntrain", type=int, default=0)
    ap.add_argument("--neval", type=int, default=0)
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    cfg = dict(CFG)
    if args.steps:
        cfg["steps"] = args.steps
    if args.ntrain:
        cfg["n_train"] = args.ntrain
    if args.neval:
        cfg["n_eval"] = args.neval
    dev = torch.device(args.device)
    print("[dev] %s threads=%d" % (dev, torch.get_num_threads()))
    arms = [a for a in args.arms.split(",") if a]
    conds = [c for c in args.conds.split(",") if c]
    seeds = [int(s) for s in args.seeds.split(",") if s]

    data, edata = {}, {}
    for ci, cond in enumerate(conds):
        t0 = time.time()
        spec = COND_SPEC[cond]
        data[cond] = build_data(cfg["n_train"], cfg["H"], cfg["W"], spec["mis"],
                                424242 + 17 * ci, spec["orc"])
        edata[cond] = build_data(cfg["n_eval"], cfg["H"], cfg["W"], spec["mis"],
                                 999000 + 17 * ci, spec["orc"])
        print("[data] %-11s %5.1fs  dark obj px/img=%.0f" % (
            cond, time.time() - t0,
            (edata[cond]["mask"] * (edata[cond]["lit"] < 0.2)).sum() / cfg["n_eval"]))

    rows = []
    for cond in conds:
        for arm in arms:
            for s in seeds:
                m = train_one(arm, cond, s, cfg, data[cond], edata[cond], dev)
                m.update(dict(arm=arm, cond=cond, seed=s))
                rows.append(m)
                print("[run] %-11s %-9s s=%d  r2_lit=%+.3f rec_dark=%.3f iou=%.3f  %4.1fs" % (
                    cond, arm, s, m["r2_lit"], m["rec_dark"], m["iou"], m["sec"]))
                with open(args.out, "w", encoding="utf-8") as f:
                    json.dump(rows, f, indent=1)

    agg = {}
    for cond in conds:
        for arm in arms:
            sel = [r for r in rows if r["arm"] == arm and r["cond"] == cond]
            if not sel:
                continue
            agg[(cond, arm)] = dict(
                r2_lit=np.mean([r["r2_lit"] for r in sel]),
                r2_lit_sd=np.std([r["r2_lit"] for r in sel]),
                rec_dark=np.mean([r["rec_dark"] for r in sel]),
                iou=np.mean([r["iou"] for r in sel]),
                params=sel[0]["params"],
                coef_cv=float(np.mean([r.get("coef_cv", float("nan")) for r in sel])),
                flow=float(np.mean([r.get("flow_abs_px", float("nan")) for r in sel])),
                gamma=float(np.mean([r.get("gamma_std", float("nan")) for r in sel])),
                sec=np.mean([r["sec"] for r in sel]),
            )

    print("")
    hdr = "| arm | params | r2_lit aligned | r2_lit misaligned | drop | rec_dark aligned | rec_dark misaligned | iou | coef_cv |"
    print(hdr)
    print("|---|---|---|---|---|---|---|---|---|")
    for arm in arms:
        a = agg.get(("aligned", arm))
        mi = agg.get(("misaligned", arm))
        if a is None or mi is None:
            continue
        print("| %s | %d | %+.3f (%.3f) | %+.3f (%.3f) | %+.3f | %.3f | %.3f | %.3f | %s |" % (
            arm, a["params"], a["r2_lit"], a["r2_lit_sd"], mi["r2_lit"], mi["r2_lit_sd"],
            mi["r2_lit"] - a["r2_lit"], a["rec_dark"], mi["rec_dark"], a["iou"],
            ("%.2f" % a["coef_cv"]) if a["coef_cv"] == a["coef_cv"] else "-"))
    with open("agg.json", "w", encoding="utf-8") as f:
        json.dump({"%s|%s" % k: v for k, v in agg.items()}, f, indent=1)


if __name__ == "__main__":
    main()