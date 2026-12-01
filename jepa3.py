"""Four-way representation comparison with a proper held-out split.

  random     untrained encoder                       (floor)
  AE         pixel reconstruction (autoencoder)      is "predict in embedding space"
  JEPA       cross-modal embedding prediction          better than "reconstruct pixels"?
  supervised trained on the probe labels              (ceiling)

Validation patches come from the last 20% of the TRAIN images, so there are enough of
them (the official val split has too few annotated frames).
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
PS, H0, W0 = 128, 256, 320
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


def build(n_each, seed, lo, hi):
    ir = np.load(os.path.join(CACHE, "train_ir.npy"), mmap_mode="r")
    vs = np.load(os.path.join(CACHE, "train_vs.npy"), mmap_mode="r")
    names = [l.strip() for l in open(os.path.join(SPLIT, "align_train.txt"),
                                    encoding="utf-8", errors="replace") if l.strip()]
    sel = np.arange(int(len(names) * lo), int(len(names) * hi))
    allb = {i: boxes_for(names[i]) for i in sel}
    rng = np.random.default_rng(seed)
    pos, neg = [], []
    for k in rng.permutation(sel):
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
    for k in rng.permutation(sel):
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
    picks = pos[:n] + neg[:n]
    y = np.array([1.0] * n + [0.0] * n, np.float32)
    c = np.array([p[3] for p in pos[:n]] + [0] * n, np.int64)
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

    def fmap(self, x):
        return self.net(x)

    def forward(self, x):
        return F.adaptive_avg_pool2d(self.fmap(x), 2).flatten(1)


class Dec(nn.Module):
    def __init__(self):
        super().__init__()
        def d(ci, co):
            return nn.ConvTranspose2d(ci, co, 4, stride=2, padding=1)
        self.net = nn.Sequential(d(64, 64), nn.GELU(), d(64, 32), nn.GELU(),
                                 d(32, 16), nn.GELU(), d(16, 1))

    def forward(self, m):
        return torch.sigmoid(self.net(m))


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
    n1, n0 = float((y == 1).sum()), float((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ridge_predict(Xtr, ytr, Xva, lam=1e-2):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    A = (Xtr - mu) / sd
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (ytr - ytr.mean()))
    return ((Xva - mu) / sd) @ w


print("[data]", flush=True)
t0 = time.time()
tr_ir, tr_vs, tr_y, tr_c = build(3000, 42, 0.0, 0.8)
va_ir, va_vs, va_y, va_c = build(1500, 7, 0.8, 1.0)
print("  train %d  val %d  (%.0fs)  classes in train positives: %s"
      % (len(tr_y), len(va_y), time.time() - t0,
         {k: int((tr_c == k).sum()) for k in (1, 2)}), flush=True)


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
        out["A" + tag] = auc(ridge_predict(Xtr, tr_y.astype(np.float64), Xva), va_y)
        mtr = (tr_c == 1) | (tr_c == 2)
        mva = (va_c == 1) | (va_c == 2)
        out["B" + tag] = auc(ridge_predict(Xtr[mtr], (tr_c[mtr] == 2).astype(np.float64),
                                           Xva[mva]), (va_c[mva] == 2).astype(np.float64))
    return out


def train_jepa(seed):
    torch.manual_seed(seed)
    enc, enc_t = Enc().to(DEV), Enc().to(DEV)
    enc_t.load_state_dict(enc.state_dict())
    for p in enc_t.parameters():
        p.requires_grad_(False)
    pred = Pred().to(DEV)
    opt = torch.optim.Adam(list(enc.parameters()) + list(pred.parameters()), lr=1e-3)
    rng = np.random.default_rng(seed)
    enc.train()
    for _ in range(1500):
        idx = rng.integers(0, len(tr_y), 64)
        a, b = tt(tr_ir, idx), tt(tr_vs, idx)
        za, zb = enc(a), enc(b)
        with torch.no_grad():
            zb_t, za_t = enc_t(b), enc_t(a)
        l = F.mse_loss(pred(za), zb_t) + F.mse_loss(pred(zb), za_t)
        va_, ca_ = vicreg(za)
        vb_, cb_ = vicreg(zb)
        loss = l + 25.0 * (va_ + vb_) + (ca_ + cb_)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for pe, pt in zip(enc.parameters(), enc_t.parameters()):
                pt.mul_(0.99).add_(0.01 * pe)
    return enc


def train_ae(seed):
    torch.manual_seed(seed)
    enc, dec = Enc().to(DEV), Dec().to(DEV)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
    rng = np.random.default_rng(seed)
    enc.train()
    for _ in range(1500):
        idx = rng.integers(0, len(tr_y), 64)
        a, b = tt(tr_ir, idx), tt(tr_vs, idx)
        loss = F.mse_loss(dec(enc.fmap(a)), a) + F.mse_loss(dec(enc.fmap(b)), b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return enc


def train_sup(seed):
    torch.manual_seed(seed)
    enc = Enc().to(DEV)
    head = nn.Linear(512, 1).to(DEV)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=1e-3)
    rng = np.random.default_rng(seed)
    enc.train()
    for _ in range(800):
        idx = rng.integers(0, len(tr_y), 64)
        z = torch.cat([enc(tt(tr_ir, idx)), enc(tt(tr_vs, idx))], 1)
        loss = F.binary_cross_entropy_with_logits(head(z).squeeze(1),
                                                  torch.from_numpy(tr_y[idx]).to(DEV))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return enc


ARMS = (("random", lambda s: Enc().to(DEV)), ("AE", train_ae),
        ("JEPA", train_jepa), ("sup", train_sup))
res = {a: [] for a, _ in ARMS}
for s in (0, 1, 2):
    for name, fn in ARMS:
        torch.manual_seed(100 + s)
        res[name].append(evaluate(fn(s)))
    print("[seed %d done]" % s, flush=True)

print("", flush=True)
print("task A = object vs background   task B = person vs car", flush=True)
print("%-8s | %-16s %-16s %-16s | %-16s %-16s %-16s"
      % ("arm", "A:IR", "A:VIS", "A:cat", "B:IR", "B:VIS", "B:cat"), flush=True)
for name, _ in ARMS:
    cells = []
    for task in ("A", "B"):
        for tag in ("IR", "VIS", "cat"):
            v = np.array([d[task + tag] for d in res[name]])
            cells.append("%.3f/%.3f" % (v.mean(), v.std()))
    print("%-8s | %-16s %-16s %-16s | %-16s %-16s %-16s"
          % (name, *cells), flush=True)
print("", flush=True)
print("cells are mean/sd over 3 seeds", flush=True)