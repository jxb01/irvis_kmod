"""Does cross-modal JEPA learn a better representation than plain concatenation?

Task: patch classification (contains an annotated object or not).  The probe is a
closed-form linear classifier on frozen features, so the comparison is about the
representation, not about head capacity.

  A random init     encoder frozen from the start          (floor)
  B supervised      same encoder trained end-to-end on labels (ceiling)
  C JEPA            cross-modal prediction in embedding space, then frozen

JEPA here is the cross-modal variant: predict the visible embedding from the infrared
one and vice versa, with an EMA target and VICReg anti-collapse.  Because the two
modalities are nearly independent (R2 = 0.018), the prediction cannot be solved by
copying.
"""
import os
import re
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

torch.set_num_threads(4)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.cuda.set_per_process_memory_fraction(0.45, 0)

CACHE = "D:/cp_dan/irvis_kmod/data_cache"
ANN = "D:/cp_dan/irvis_kmod/data_raw/flir/align/Annotations"
PS = 128
H0, W0 = 256, 320
SX, SY = W0 / 640.0, H0 / 512.0


def boxes_for(name):
    p = os.path.join(ANN, name + ".xml")
    if not os.path.exists(p):
        return []
    t = open(p, encoding="utf-8", errors="replace").read()
    out = []
    for m in re.finditer(r"<bndbox>\s*<xmin>(\d+)</xmin>\s*<ymin>(\d+)</ymin>\s*<xmax>(\d+)</xmax>\s*<ymax>(\d+)</ymax>", t):
        x1, y1, x2, y2 = [int(v) for v in m.groups()]
        out.append((x1 * SX, y1 * SY, x2 * SX, y2 * SY))
    return out


def overlap(box, x0, y0, s):
    x1, y1, x2, y2 = box
    ix = max(0.0, min(x2, x0 + s) - max(x1, x0))
    iy = max(0.0, min(y2, y0 + s) - max(y1, y0))
    area = max((x2 - x1) * (y2 - y1), 1e-6)
    return (ix * iy) / area


def build(split, n_each, seed):
    ir = np.load(os.path.join(CACHE, split + "_ir.npy"), mmap_mode="r")
    vs = np.load(os.path.join(CACHE, split + "_vs.npy"), mmap_mode="r")
    names = [l.strip() for l in open(os.path.join(
        "D:/cp_dan/irvis_kmod/data_raw/flir/align",
        "align_train.txt" if split == "train" else "align_validation.txt"),
        encoding="utf-8", errors="replace") if l.strip()]
    allboxes = {i: boxes_for(names[i]) for i in range(len(names))}
    rng = np.random.default_rng(seed)
    pos, neg = [], []
    if split == "train":
        nb = sum(1 for v in allboxes.values() if v)
        print("  sanity: %d/%d images carry boxes" % (nb, len(names)), flush=True)

    # positives: crop centred on an annotated object
    for k in rng.permutation(len(names)):
        if len(pos) >= n_each:
            break
        bx = allboxes[k]
        if not bx:
            continue
        for _ in range(8):
            b = bx[int(rng.integers(len(bx)))]
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            x0 = int(np.clip(cx - PS / 2 + rng.integers(-8, 9), 0, W0 - PS))
            y0 = int(np.clip(cy - PS / 2 + rng.integers(-8, 9), 0, H0 - PS))
            if max(overlap(bb, x0, y0, PS) for bb in bx) > 0.6:
                pos.append((k, y0, x0))
                break

    # negatives: any crop with no overlap at all, drawn from the whole split
    for k in rng.permutation(len(names)):
        if len(neg) >= n_each:
            break
        bx = allboxes[k]
        for _ in range(10):
            x0 = int(rng.integers(0, W0 - PS + 1))
            y0 = int(rng.integers(0, H0 - PS + 1))
            if not bx or max(overlap(bb, x0, y0, PS) for bb in bx) == 0.0:
                neg.append((k, y0, x0))
                break

    n = min(len(pos), len(neg))
    pos, neg = pos[:n], neg[:n]
    picks = pos + neg
    y = np.array([1.0] * n + [0.0] * n, np.float32)
    ai = np.stack([ir[k, a:a + PS, b:b + PS] for k, a, b in picks]).astype(np.float32) / 255.0
    av = np.stack([vs[k, a:a + PS, b:b + PS] for k, a, b in picks]).astype(np.float32) / 255.0
    return ai, av, y


print("[data] building patches", flush=True)
t0 = time.time()
tr_ir, tr_vs, tr_y = build("train", 3000, 42)
va_ir, va_vs, va_y = build("val", 800, 7)
print("  train %s pos %.0f%%   val %s pos %.0f%%   %.0fs"
      % (tr_ir.shape, 100 * tr_y.mean(), va_ir.shape, 100 * va_y.mean(),
         time.time() - t0), flush=True)


def t(a, idx):
    return torch.from_numpy(a[idx]).unsqueeze(1).to(DEV)


class Enc(nn.Module):
    def __init__(self):
        super().__init__()
        def c(ci, co, s):
            return nn.Conv2d(ci, co, 3, stride=s, padding=1)
        self.net = nn.Sequential(c(1, 32, 2), nn.GELU(), c(32, 64, 2), nn.GELU(),
                                 c(64, 64, 2), nn.GELU(), c(64, 64, 2), nn.GELU())

    def forward(self, x):
        h = self.net(x)
        return F.adaptive_avg_pool2d(h, 2).flatten(1)


class Pred(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, d))

    def forward(self, z):
        return self.net(z)


def vicreg(z, eps=1e-4):
    z = z - z.mean(0, keepdim=True)
    std = torch.sqrt(z.var(0) + eps)
    var_loss = F.relu(1.0 - std).mean()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    cov_loss = (off ** 2).sum() / z.shape[1]
    return var_loss, cov_loss


def probe_auc(feat_tr, y_tr, feat_va, y_va, lam=1e-2):
    """Closed-form ridge on +-1 labels, scored by AUC (threshold free)."""
    X = feat_tr.double().cpu().numpy()
    Xv = feat_va.double().cpu().numpy()
    y = y_tr.astype(np.float64)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    X = (X - mu) / sd
    Xv = (Xv - mu) / sd
    A = X.T @ X + lam * np.eye(X.shape[1])
    w = np.linalg.solve(A, X.T @ (y - y.mean()))
    pred = Xv @ w
    order = np.argsort(pred)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(pred) + 1)
    n1 = float((y_va == 1).sum())
    n0 = float((y_va == 0).sum())
    auc = (ranks[y_va == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return float(auc)


def features(enc, a, idx):
    enc.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(idx), 64):
            sl = idx[i:i + 64]
            outs.append(enc(t(a, sl)).cpu())
    return torch.cat(outs)


def evaluate(tag, enc, extra=None):
    tr_idx = np.arange(len(tr_y))
    va_idx = np.arange(len(va_y))
    fi_tr = features(enc, tr_ir, tr_idx)
    fi_va = features(enc, va_ir, va_idx)
    fv_tr = features(enc, tr_vs, tr_idx)
    fv_va = features(enc, va_vs, va_idx)
    acc_ir = probe_auc(fi_tr, tr_y, fi_va, va_y)
    acc_vs = probe_auc(fv_tr, tr_y, fv_va, va_y)
    acc_cat = probe_auc(torch.cat([fi_tr, fv_tr], 1), tr_y,
                        torch.cat([fi_va, fv_va], 1), va_y)
    print("%-14s  AUC: IR-only %.3f   VIS-only %.3f   concat %.3f"
          % (tag, acc_ir, acc_vs, acc_cat), flush=True)
    return acc_cat


print("", flush=True)
print("%-14s  %s" % ("encoder", "linear-probe AUC on held-out patches"), flush=True)
print("%-14s  AUC: IR-only 0.500   VIS-only 0.500   concat 0.500   (chance level)"
      % "reference", flush=True)

torch.manual_seed(0)
enc_rand = Enc().to(DEV)
evaluate("random init", enc_rand)

print("[JEPA] pretraining", flush=True)
torch.manual_seed(1)
enc = Enc().to(DEV)
enc_t = Enc().to(DEV)
enc_t.load_state_dict(enc.state_dict())
for p in enc_t.parameters():
    p.requires_grad_(False)
pred = Pred().to(DEV)
opt = torch.optim.Adam(list(enc.parameters()) + list(pred.parameters()), lr=1e-3)
rng = np.random.default_rng(1)
t0 = time.time()
for step in range(1500):
    idx = rng.integers(0, len(tr_y), 64)
    a, b = t(tr_ir, idx), t(tr_vs, idx)
    za, zb = enc(a), enc(b)
    with torch.no_grad():
        zb_t = enc_t(b)
        za_t = enc_t(a)
    l_pred = F.mse_loss(pred(za), zb_t) + F.mse_loss(pred(zb), za_t)
    va_, ca_ = vicreg(za)
    vb_, cb_ = vicreg(zb)
    loss = l_pred + 25.0 * (va_ + vb_) + 1.0 * (ca_ + cb_)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    with torch.no_grad():
        for pe, pt in zip(enc.parameters(), enc_t.parameters()):
            pt.mul_(0.99).add_(0.01 * pe)
print("  done in %.0fs  loss %.4f" % (time.time() - t0, float(loss)), flush=True)

evaluate("JEPA", enc)

print("[supervised] same encoder, trained on the labels", flush=True)
torch.manual_seed(2)
enc_s = Enc().to(DEV)
head = nn.Linear(256 * 2, 1).to(DEV)
opt = torch.optim.Adam(list(enc_s.parameters()) + list(head.parameters()), lr=1e-3)
rng = np.random.default_rng(2)
for step in range(800):
    idx = rng.integers(0, len(tr_y), 64)
    z = torch.cat([enc_s(t(tr_ir, idx)), enc_s(t(tr_vs, idx))], 1)
    logit = head(z).squeeze(1)
    loss = F.binary_cross_entropy_with_logits(logit, torch.from_numpy(tr_y[idx]).to(DEV))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
evaluate("supervised", enc_s)
print("", flush=True)
print("note: probe is a closed-form ridge on frozen features; supervised row is the", flush=True)
print("same encoder trained end-to-end on the labels (ceiling for this encoder).", flush=True)