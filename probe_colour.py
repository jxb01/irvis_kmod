"""What exactly do we lose when going RGB -> L, and what else is lost?"""
import os
import numpy as np
from PIL import Image

B = "D:/cp_dan/irvis_kmod/data_raw/flir/align/JPEGImages/"
names = [f[: -len("_RGB.jpg")] for f in sorted(os.listdir(B)) if f.endswith("_RGB.jpg")][:60]

sat_ir, sat_vis = [], []
cc, chroma_sd = [], []

for nm in names:
    th = np.asarray(Image.open(B + nm + "_PreviewData.jpeg").convert("L"), np.float32)
    rgb = np.asarray(Image.open(B + nm + "_RGB.jpg").convert("RGB"), np.float32)
    sat_ir.append(float(((th <= 1) | (th >= 254)).mean()))
    g = rgb.mean(2)
    sat_vis.append(float(((g <= 1) | (g >= 254)).mean()))
    r, gg, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    cc.append([np.corrcoef(r.ravel(), gg.ravel())[0, 1],
               np.corrcoef(gg.ravel(), b.ravel())[0, 1],
               np.corrcoef(r.ravel(), b.ravel())[0, 1]])
    chroma_sd.append(float(np.std(r - gg)))

print("clipped fraction (0 or 255):  IR %.2f%%   VIS %.2f%%"
      % (100 * np.mean(sat_ir), 100 * np.mean(sat_vis)))
print("inter-channel correlation  R-G %.3f   G-B %.3f   R-B %.3f"
      % tuple(np.mean(cc, axis=0)))
print("std of (R-G) across images: mean %.2f" % np.mean(chroma_sd))

# is chroma predictable from luma?  if yes it adds nothing
X, Y = [], []
for nm in names[:25]:
    rgb = np.asarray(Image.open(B + nm + "_RGB.jpg").convert("RGB"), np.float32)
    L_ = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    X.append(L_.ravel())
    Y.append((rgb[:, :, 0] - rgb[:, :, 1]).ravel())
X = np.concatenate(X)[:, None].astype(np.float64)
Y = np.concatenate(Y).astype(np.float64)
A = np.c_[X, np.ones_like(X)]
w, *_ = np.linalg.lstsq(A, Y, rcond=None)
pred = A @ w
r2 = 1 - ((Y - pred) ** 2).sum() / (((Y - Y.mean()) ** 2).sum() + 1e-9)
print("chroma (R-G) predicted from luma: R2 = %+.4f" % r2)

# how much high-frequency detail survives my 640x512 -> 320x256 resize
nm = names[0]
rgb = Image.open(B + nm + "_RGB.jpg").convert("L")
hi = np.asarray(rgb, np.float32)
lo = np.asarray(rgb.resize((320, 256), Image.BICUBIC), np.float32)
def hf(x):
    k = np.ones((5, 5), np.float32) / 25.0
    p = np.pad(x, 2, mode="reflect")
    acc = np.zeros_like(x)
    for i in range(5):
        for j in range(5):
            acc += p[i:i + x.shape[0], j:j + x.shape[1]]
    return x - acc / 25.0
print("")
print("high-frequency energy  640x512: %.2f   320x256: %.2f   retained: %.0f%%"
      % (hf(hi).std(), hf(lo).std(), 100 * hf(lo).std() / hf(hi).std()))