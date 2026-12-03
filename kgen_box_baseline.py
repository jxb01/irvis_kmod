"""Trivial box baselines: is the network even learning the task?"""
import os
import re
import numpy as np

CACHE = "D:/cp_dan/irvis_kmod/data_cache"
ANN = "D:/cp_dan/irvis_kmod/data_raw/flir/align/Annotations"
SPLIT = "D:/cp_dan/irvis_kmod/data_raw/flir/align"
PS, H0, W0 = 128, 256, 320
SX, SY = W0 / 640.0, H0 / 512.0


def boxes_for(name):
    p = os.path.join(ANN, name + ".xml")
    if not os.path.exists(p):
        return []
    t = open(p, encoding="utf-8", errors="replace").read()
    out = []
    for m in re.finditer(r"<object>(.*?)</object>", t, re.S):
        bb = re.search(r"<xmin>(\d+)</xmin>\s*<ymin>(\d+)</ymin>\s*"
                       r"<xmax>(\d+)</xmax>\s*<ymax>(\d+)</ymax>", m.group(1))
        if bb:
            x1, y1, x2, y2 = [int(v) for v in bb.groups()]
            out.append((x1 * SX, y1 * SY, x2 * SX, y2 * SY))
    return out


def build(n_target, seed, lo, hi):
    names = [l.strip() for l in open(os.path.join(SPLIT, "align_train.txt"),
                                    encoding="utf-8", errors="replace") if l.strip()]
    sel = np.arange(int(len(names) * lo), int(len(names) * hi))
    allb = {i: boxes_for(names[i]) for i in sel}
    rng = np.random.default_rng(seed)
    picks = []
    for k in rng.permutation(sel):
        if len(picks) >= n_target:
            break
        bx = allb[k]
        if not bx:
            continue
        b = bx[int(rng.integers(len(bx)))]
        bw, bh = b[2] - b[0], b[3] - b[1]
        if bw < 8 or bh < 8:
            continue
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        x0 = int(np.clip(cx - PS / 2, 0, W0 - PS))
        y0 = int(np.clip(cy - PS / 2, 0, H0 - PS))
        x1, y1 = max(b[0] - x0, 0.0), max(b[1] - y0, 0.0)
        x2, y2 = min(b[2] - x0, float(PS)), min(b[3] - y0, float(PS))
        if (x2 - x1) < 6 or (y2 - y1) < 6:
            continue
        if ((x2 - x1) * (y2 - y1)) / (bw * bh) < 0.5:
            continue
        picks.append(((x1 + x2) / 2 / PS, (y1 + y2) / 2 / PS,
                      (x2 - x1) / PS, (y2 - y1) / PS))
    return np.array(picks, np.float32)


def iou(p, g):
    p, g = p * PS, g * PS
    px1, py1 = p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2
    px2, py2 = p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2
    gx1, gy1 = g[:, 0] - g[:, 2] / 2, g[:, 1] - g[:, 3] / 2
    gx2, gy2 = g[:, 0] + g[:, 2] / 2, g[:, 1] + g[:, 3] / 2
    ix = np.clip(np.minimum(px2, gx2) - np.maximum(px1, gx1), 0, None)
    iy = np.clip(np.minimum(py2, gy2) - np.maximum(py1, gy1), 0, None)
    inter = ix * iy
    return inter / (p[:, 2] * p[:, 3] + g[:, 2] * g[:, 3] - inter + 1e-8)


tr = build(2000, 42, 0.0, 0.8)
va = build(600, 7, 0.8, 1.0)
mu = tr.mean(0)
print("val boxes: mean %.3f %.3f  mean wh %.3f %.3f  (%.1f x %.1f px)"
      % (va[:, 0].mean(), va[:, 1].mean(), va[:, 2].mean(), va[:, 3].mean(),
         va[:, 2].mean() * PS, va[:, 3].mean() * PS))
print("")
print("%-34s %8s" % ("baseline", "mean IoU"))
print("%-34s %8.3f" % ("predict the training mean box",
                       iou(np.tile(mu, (len(va), 1)), va).mean()))
print("%-34s %8.3f" % ("predict centre + training mean size",
                       iou(np.tile(np.array([0.5, 0.5, mu[2], mu[3]]), (len(va), 1)),
                           va).mean()))
print("%-34s %8.3f" % ("predict centre + val mean size (oracle size)",
                       iou(np.tile(np.array([0.5, 0.5, va[:, 2].mean(), va[:, 3].mean()]),
                                   (len(va), 1)), va).mean()))
print("%-34s %8.3f" % ("oracle box shifted by 2 px",
                       iou(va + np.array([2 / PS, 2 / PS, 0, 0]), va).mean()))
print("%-34s %8.3f" % ("oracle box, size scaled 1.2x",
                       iou(va * np.array([1, 1, 1.2, 1.2]), va).mean()))
print("")
print("reported network (static x4): 0.335")