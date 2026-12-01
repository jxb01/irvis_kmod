import os
import numpy as np
from PIL import Image

B = "D:/cp_dan/irvis_kmod/data_raw/flir/align/JPEGImages/"
fs = sorted(os.listdir(B))[:6]
for f in fs:
    im = Image.open(B + f)
    print("%-34s mode=%-4s size=%s" % (f, im.mode, im.size))

print("")
ci = np.load("D:/cp_dan/irvis_kmod/data_cache/train_ir.npy", mmap_mode="r")
cv = np.load("D:/cp_dan/irvis_kmod/data_cache/train_vs.npy", mmap_mode="r")
print("cached IR:", ci.shape, ci.dtype)
print("cached VS:", cv.shape, cv.dtype)
print("-> fed to the network as 1 + 1 channels")

a = np.asarray(Image.open(B + "FLIR_00002_RGB.jpg").convert("RGB")).astype(np.float32)
g = np.asarray(Image.open(B + "FLIR_00002_RGB.jpg").convert("L")).astype(np.float32)
rec = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
print("")
print("convert(L) == 0.299R+0.587G+0.114B ?  max|diff| = %.2f" % np.abs(rec - g).max())
rg = a[:, :, 0] - a[:, :, 1]
print("colour spread (R-G): mean %.1f  sd %.1f" % (rg.mean(), rg.std()))
print("fraction of pixels with |R-G| > 20: %.1f%%" % (100.0 * (np.abs(rg) > 20).mean()))