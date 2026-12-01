import numpy as np
from PIL import Image

B = "D:/cp_dan/irvis_kmod/data_raw/flir/align/JPEGImages/"
name = "FLIR_00002"
rgb = Image.open(B + name + "_RGB.jpg")
th = Image.open(B + name + "_PreviewData.jpeg")
print("RGB  :", rgb.mode, rgb.size)
print("THERM:", th.mode, th.size)
a = np.asarray(rgb.convert("RGB"), dtype=np.float32)
b = np.asarray(th.convert("RGB"), dtype=np.float32)
print("RGB   mean per channel:", np.round(a.mean(axis=(0, 1)), 1))
print("THERM mean per channel:", np.round(b.mean(axis=(0, 1)), 1))

# is the thermal a colour-mapped single channel?  then R,G,B are functions of each other
for i, j in ((0, 1), (1, 2), (0, 2)):
    x, y = b[:, :, i].ravel(), b[:, :, j].ravel()
    print("  corr(therm ch%d, ch%d) = %+.3f" % (i, j, np.corrcoef(x, y)[0, 1]))

vis = rgb.convert("L").resize((256, 256), Image.BICUBIC)
thg = th.convert("L").resize((256, 256), Image.BICUBIC)
out = Image.new("L", (768, 256))
out.paste(vis, (0, 0))
out.paste(thg, (256, 0))
out.paste(Image.fromarray(np.clip(0.5 * np.asarray(vis, np.float32) + 0.5 * np.asarray(thg, np.float32), 0, 255).astype(np.uint8)), (512, 0))
out.save("D:/cp_dan/irvis_kmod/data_raw/sample_pair.png")
print("saved preview")

# luminance-only statistics of the thermal to see whether it is a palette ramp
g = np.asarray(th.convert("L"), dtype=np.float32)
print("thermal gray: min %.0f max %.0f std %.1f" % (g.min(), g.max(), g.std()))