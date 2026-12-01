"""JEPA vs random init vs supervised, with enough val patches and seeds to decide.

Two probe tasks at different difficulty:
  A  object vs background   (balanced, 2000 val patches)
  B  person vs car          (positives only, finer)

Patch arrays are kept as uint8 (10k patches would be 1.3 GB as float32).
"""
import os
import re
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.cuda.set_per_process_memory_fraction(0.45, 0)

CACHE = "D:/cp_dan/irvis_kmod/data_cache"
ANN = "D:/cp_dan/irvis_kmod/data_raw/flir/align/Annotations"
SPLIT = "D:/cp_dan/irvis_kmod/data_raw/flir/align"
PS = 128
H0, W0 = 256, 320
SX, SY = W0 / 640.0, H0 / 512.0
CLS = {"person": 1, "car": 2, "bicycle": 3}


def boxes_for(name):
    p = os.path.join(ANN, name + ".xml")
    if not os.path.exists(p):
        return []
    t = open(p, encoding="utf-8", errors="replace").read()
    out = []
    for m in re.finditer(r"<object>(.*?)</object>", t, re.S):
        blk = m.group(1)
        nm = re.search(r"<name>([^<]+)</name>", blk)
        bb = re.search(r"<xmin>(\d+)</xmin>\s*<ymin>(\d+)</ymin>\s*"
                       r"<xmax>(\d+)</xmax>\s*<ymax>(\d+)</ymax>", blk)
        if not bb:
            continue
        x1, y1, x2, y2 = [int(v) for v in bb.groups()]
        c = CLS.get((nm.group(1).strip().lower() if nm else ""), 0)
        out.append((x1 * SX, y1 * SY, x2 * SX, y2 * SY, c))
    return out


def overlap(box, x0, y0, s):
    x1, y1, x2, y2 = box[:4]
    ix = max(0.0, min(x2, x0 + s) - max(x1, x0))
    iy = max(0.0, min(y2, y0 + s) - max(y1, y0))
    return (ix * iy) / max((x2 - x1) * (y2 - y1), 1e-6)


def build(split, n_each, seed):
    ir = np.load(os.path.join(CACHE, split + "_ir.npy"), mmap_mode="r")
    vs = np.load(os.path.join(CACHE, split + "_vs.npy"), mmap_mode="r")
    names = [l.strip() for l in open(os.path.join(
        SPLIT, "align_train.txt" if split == "train" else "align_validation.txt"),
        encoding="utf-8", errors="replace") if l.strip()]
    allb = {i: boxes_for(names[i]) for i in range(len(names))}
    rng = np.random.default_rng(seed)
    pos, neg = [], []
    for k in rng.permutation(len(names)):
        if len(pos) >= n_each:
            break
        bx = allb[k]
        if not bx:
            continue
        for _ in range(8):
            b = bx[int(rng.integers(len(bx)))]
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            x0 = int(np.clip(cx - PS / 2 + rng.integers(-8, 9), 0, W0 - PS))
            y0 = int(np.clip(cy - PS / 2 + rng.integers(-8, 9), 0, H0 - PS))
            if max(overlap(bb, x0, y0, PS) for bb in bx) > 0.6:
                pos.append((k, y0, x0, b[4]))
                break
    for k in rng.permutation(len(names)):
        if len(neg) >= n_each:
            break
        bx = allb[k]
        for _ in range(10):
            x0 = int(rng.integers(0, W0 - PS + 1))
            y0 = int(rng.integers(0, H0 - PS + 1))
            if not bx or max(overlap(bb, x0, y0, PS) for bb in bx) == 0.0:
                neg.append((k, y0, x0, 0))
                break
    n = min(len(pos), len(neg))
    pos, neg = pos[:n], neg[:n]
    picks = pos + neg
    y = np.array([1.0] * n + [0.0] * n, np.float32)
    c = np.array([p[3] for p in pos] + [0] * n, np.int64)
    ai = np.stack([ir[k, a:a + PS, b:b + PS] for k, a, b, _ in picks]).astype(np.uint8)
    av = np.stack([vs[k, a:a + PS, b:b + PS] for k, a, b, _ in picks]).astype(np.uint8)
    return ai, av, y, c


def tt(a, idx):
    return torch.from_numpy(a[idx].astype(np.float32) / 255.0).unsqueeze(1).to(DEV)


class Enc(nn.Module):
    def __init__(self):
        super().__init__()
        def c(ci, co, s):
            return nn.Conv2d(ci, co, 3, stride=s, padding=1)
        self.net = nn.Sequential(c(1, 32, 2), nn.GELU(), c(32, 64, 2), nn.GELU(),
                                 c(64, 64, 2), nn.GELU(), c(64, 64, 2), nn.GELU())

    def forward(self, x):
        return F.adaptive_avg_pool2d(self.net(x), 2).flatten(1)


class Pred(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, d))

    def forward(self, z):
        return self.net(z)


def vicreg(z, eps=1e-4):
    z = z - z.mean(0, keepdim=True)
    std = torch.sqrt(z.var(0) + eps)
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return F.relu(1.0 - std).mean(), (off ** 2).sum() / z.shape[1]


def auc(pred, y):
    order = np.argsort(pred)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(pred) + 1)
    n1 = float((y == 1).sum())
    n0 = float((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ridge_predict(Xtr, ytr, Xva, lam=1e-2):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    A = (Xtr - mu) / sd
    B = (Xva - mu) / sd
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (ytr - ytr.mean()))
    return B @ w


print("[data]", flush=True)
t0 = time.time()
tr_ir, tr_vs, tr_y, tr_c = build("train", 3000, 42)
va_ir, va_vs, va_y, va_c = build("val", 2000, 7)
print("  train %d  val %d  (%.0fs)  positives by class: %s"
      % (len(tr_y), len(va_y), time.time() - t0,
         {k: int((tr_c == k).sum()) for k in (1, 2, 3)}), flush=True)


def feats(enc, a, b):
    enc.eval()
    fa, fb = [], []
    with torch.no_grad():
        for i in range(0, len(a), 64):
            idx = np.arange(i, min(i + 64, len(a)))
            fa.append(enc(tt(a, idx)).cpu())
            fb.append(enc(tt(b, idx)).cpu())
    return torch.cat(fa).numpy().astype(np.float64), torch.cat(fb).numpy().astype(np.float64)


def evaluate(enc):
    fi_tr, fv_tr = feats(enc, tr_ir, tr_vs)
    fi_va, fv_va = feats(enc, va_ir, va_vs)
    out = {}
    for tag, Xtr, Xva in (("IR", fi_tr, fi_va), ("VIS", fv_tr, fv_va),
                          ("cat", np.concatenate([fi_tr, fv_tr], 1),
                           np.concatenate([fi_va, fv_va], 1))):
        out["A_" + tag] = auc(ridge_predict(Xtr, tr_y.astype(np.float64), Xva), va_y)
        mtr = (tr_c == 1) | (tr_c == 2)
        mva = (va_c == 1) | (va_c == 2)
        ytr2 = (tr_c[mtr] == 2).astype(np.float64)
        yva2 = (va_c[mva] == 2)
        out["B_" + tag] = auc(ridge_predict(Xtr[mtr], ytr2, Xva[mva]), yva2.astype(np.float64))
    return out


def run_jepa(seed):
    torch.manual_seed(seed)
    enc, enc_t = Enc().to(DEV), Enc().to(DEV)
    enc_t.load_state_dict(enc.state_dict())
    for p in enc_t.parameters():
        p.requires_grad_(False)
    pred = Pred().to(DEV)
    opt = torch.optim.Adam(list(enc.parameters()) + list(pred.parameters()), lr=1e-3)
    rng = np.random.default_rng(seed)
    enc.train()
    for step in range(1500):
        idx = rng.integers(0, len(tr_y), 64)
        a, b = tt(tr_ir, idx), tt(tr_vs, idx)
        za, zb = enc(a), enc(b)
        with torch.no_grad():
            zb_t, za_t = enc_t(b), enc_t(a)
        l_pred = F.mse_loss(pred(za), zb_t) + F.mse_loss(pred(zb), za_t)
        va_, ca_ = vicreg(za)
        vb_, cb_ = vicreg(zb)
        loss = l_pred + 25.0 * (va_ + vb_) + (ca_ + cb_)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for pe, pt in zip(enc.parameters(), enc_t.parameters()):
                pt.mul_(0.99).add_(0.01 * pe)
    return enc


def run_sup(seed):
    torch.manual_seed(seed)
    enc = Enc().to(DEV)
    head = nn.Linear(512, 1).to(DEV)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=1e-3)
    rng = np.random.default_rng(seed)
    enc.train()
    for step in range(800):
        idx = rng.integers(0, len(tr_y), 64)
        z = torch.cat([enc(tt(tr_ir, idx)), enc(tt(tr_vs, idx))], 1)
        loss = F.binary_cross_entropy_with_logits(
            head(z).squeeze(1), torch.from_numpy(tr_y[idx]).to(DEV))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return enc


SEEDS = (0, 1, 2)
res = {"random": [], "jepa": [], "sup": []}
for s in SEEDS:
    torch.manual_seed(100 + s)
    res["random"].append(evaluate(Enc().to(DEV)))
    res["jepa"].append(evaluate(run_jepa(s)))
    res["sup"].append(evaluate(run_sup(s)))
    print("[seed %d done]" % s, flush=True)

print("", flush=True)
print("%-9s %-14s %-14s %-14s" % ("arm", "task A: IR / VIS / cat", "task B: IR / VIS / cat", ""))
print("%-9s %6s %6s %6s  %6s %6s %6s" % ("", "IR", "VIS", "cat", "IR", "VIS", "cat"), flush=True)
for arm in ("random", "jepa", "sup"):
    row = []
    for task in ("A", "B"):
        for tag in ("IR", "VIS", "cat"):
            v = np.array([d[task + "_" + tag] for d in res[arm]])
            row.append("%.3f±%.3f" % (v.mean(), v.std()))
    print("%-9s %s  %s" % (arm, " ".join(row[:3]), " ".join(row[3:])), flush=True)
print("", flush=True)
print("task A = object vs background (4000 val patches, balanced)", flush=True)
print("task B = person vs car among object patches", flush=True)