"""Real IR/VIS pairs: FLIR-aligned (jsonhash/FLIR_aligned), 4129 train / 1013 val."""
import os
import numpy as np
from PIL import Image

from data import _warp_batch, _blur

ROOT = "D:/cp_dan/irvis_kmod/data_raw/flir/align"
CACHE = "D:/cp_dan/irvis_kmod/data_cache"
H0, W0 = 256, 320
TARGET_RMS = 0.99


def _split(name):
    with open(os.path.join(ROOT, name), encoding="utf-8", errors="replace") as f:
        return [l.strip() for l in f if l.strip()]


def prepare(force=False):
    os.makedirs(CACHE, exist_ok=True)
    for split, txt in (("train", "align_train.txt"), ("val", "align_validation.txt")):
        fi = os.path.join(CACHE, split + "_ir.npy")
        fv = os.path.join(CACHE, split + "_vs.npy")
        if os.path.exists(fi) and os.path.exists(fv) and not force:
            print("%s already cached" % split, flush=True)
            continue
        names = _split(txt)
        n = len(names)
        ir = np.zeros((n, H0, W0), np.uint8)
        vs = np.zeros((n, H0, W0), np.uint8)
        for k, nm in enumerate(names):
            # split files name the thermal image, e.g. "FLIR_00258_PreviewData"
            base = nm[:-len("_PreviewData")] if nm.endswith("_PreviewData") else nm
            th = Image.open(os.path.join(ROOT, "JPEGImages", nm + ".jpeg")).convert("L")
            rgb = Image.open(os.path.join(ROOT, "JPEGImages", base + "_RGB.jpg")).convert("L")
            ir[k] = np.asarray(th.resize((W0, H0), Image.BICUBIC))
            vs[k] = np.asarray(rgb.resize((W0, H0), Image.BICUBIC))
            if k % 500 == 0:
                print("  %s %d/%d" % (split, k, n), flush=True)
        np.save(fi, ir)
        np.save(fv, vs)
        print("cached %s: %d pairs" % (split, n), flush=True)


def build_data(n, H, W, misalign, seed, oracle=False):
    split = "val" if seed >= 900000 else "train"
    ir = np.load(os.path.join(CACHE, split + "_ir.npy"), mmap_mode="r")
    vs = np.load(os.path.join(CACHE, split + "_vs.npy"), mmap_mode="r")
    N = ir.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N, n) if split == "train" else (np.arange(n) % N)
    oi = np.zeros((n, H, W), np.float32)
    ov = np.zeros((n, H, W), np.float32)
    for i, k in enumerate(idx):
        y0 = int(rng.integers(0, H0 - H + 1)) if H0 > H else 0
        x0 = int(rng.integers(0, W0 - W + 1)) if W0 > W else 0
        oi[i] = ir[k, y0:y0 + H, x0:x0 + W].astype(np.float32) / 255.0
        ov[i] = vs[k, y0:y0 + H, x0:x0 + W].astype(np.float32) / 255.0
    dy = np.zeros((n, H, W), np.float32)
    dx = np.zeros((n, H, W), np.float32)
    if misalign:
        r2 = np.random.default_rng(seed + 1)
        r3 = np.random.default_rng(seed + 2)
        dy = _blur(1.6 * np.tanh(0.9 * r2.normal(size=(n, H, W))), 3.0)
        dx = _blur(1.6 * np.tanh(0.9 * r3.normal(size=(n, H, W))), 3.0)
        # smoothing shrinks the amplitude by more than an order of magnitude; rescale
        # so the injected misregistration has rms ~1.4 px like the synthetic setup
        dy *= TARGET_RMS / (dy.std() + 1e-9)
        dx *= TARGET_RMS / (dx.std() + 1e-9)
        dy = dy.astype(np.float32)
        dx = dx.astype(np.float32)
        ov = _warp_batch(ov, dy, dx)
        if oracle:
            ov = _warp_batch(ov, -dy, -dx)
    return dict(ir=oi, vs=ov, dy=dy, dx=dx)


if __name__ == "__main__":
    prepare()