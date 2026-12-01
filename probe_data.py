"""Do the two modalities carry their information in the same places?

Corrections over the first attempt: VIS gradients are dominated by sensor noise
(sigma = 0.03) and IR is deliberately blurred, so raw gradient maps are
uncorrelated for a reason that has nothing to do with geometry.  Smooth both before
differentiating, and compute every correlation WITHIN an image rather than pooling
all pixels (pooling is dominated by between-image variance).
"""
import numpy as np
from data import build_data

d = build_data(256, 48, 48, False, 7)


def box3(x):
    p = np.pad(x, 1, mode="reflect")
    s = np.zeros_like(x)
    for i in range(3):
        for j in range(3):
            s += p[i:i + x.shape[0], j:j + x.shape[1]]
    return s / 9.0


def gm(x):
    gx = np.diff(x, axis=1, prepend=x[:, :1])
    gy = np.diff(x, axis=0, prepend=x[:1, :])
    return np.sqrt(gx * gx + gy * gy + 1e-12)


def cw(a, b, m=None):
    if m is not None:
        a, b = a[m], b[m]
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    if a.size < 20 or a.std() < 1e-9 or b.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


c_all, c_bright, jac = [], [], []
c_tex_vis_b, c_tex_vis_d, c_tex_ir_b, c_tex_ir_d = [], [], [], []
c_mask_lit = []
for i in range(256):
    ir, vs = box3(d["ir"][i]), box3(d["vs"][i])
    gi, gv = gm(ir), gm(vs)
    bright = d["lit"][i] > 0.5
    dark = d["lit"][i] < 0.2
    c_all.append(cw(gi, gv))
    c_bright.append(cw(gi, gv, bright))
    ti, tv = np.quantile(gi, 0.75), np.quantile(gv, 0.75)
    A, B = gi > ti, gv > tv
    jac.append((A & B).sum() / max((A | B).sum(), 1))
    c_mask_lit.append(cw(d["mask"][i], d["lit"][i]))
    c_tex_vis_b.append(cw(d["tex"][i], vs, bright))
    c_tex_vis_d.append(cw(d["tex"][i], vs, dark))
    c_tex_ir_b.append(cw(d["tex"][i], ir, bright))
    c_tex_ir_d.append(cw(d["tex"][i], ir, dark))

m = lambda v: np.nanmean(v)
print("structure, after 3x3 smoothing, correlation WITHIN each image:")
print("  corr(|grad IR|, |grad VIS|), all pixels   = %+.3f" % m(c_all))
print("  corr(|grad IR|, |grad VIS|), bright only  = %+.3f" % m(c_bright))
print("  top-quartile edge overlap (Jaccard)       = %.3f" % m(jac))
print("")
print("detail, correlation WITHIN each image:")
print("  bright (lit>0.5)  corr(tex, VIS) = %+.3f   corr(tex, IR) = %+.3f"
      % (m(c_tex_vis_b), m(c_tex_ir_b)))
print("  dark   (lit<0.2)  corr(tex, VIS) = %+.3f   corr(tex, IR) = %+.3f"
      % (m(c_tex_vis_d), m(c_tex_ir_d)))
print("")
print("  corr(mask, lit)  = %+.3f   (negative = objects live where VIS is blind)"
      % m(c_mask_lit))
print("")
q = np.quantile(d["lit"], [0.1, 0.25, 0.5, 0.75, 0.9])
print("lit quantiles 10/25/50/75/90 = " + "  ".join("%.3f" % v for v in q))
print("fraction of pixels with lit < 0.05 = %.1f%%" % (100.0 * (d["lit"] < 0.05).mean()))
for thr in (0.05, 0.1, 0.2):
    mm = d["lit"] < thr
    cc = []
    for i in range(256):
        cc.append(cw(d["tex"][i], box3(d["vs"][i]), mm[i]))
    print("corr(tex, VIS) for lit < %.2f : %+.3f  (n=%d px)" % (thr, m(cc), mm.sum()))