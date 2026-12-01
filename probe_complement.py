"""Are the two modalities of FLIR-aligned actually complementary?"""
import numpy as np
import realdata

d = realdata.build_data(200, 128, 128, False, 999123)
ir, vs = d["ir"].astype(np.float64), d["vs"].astype(np.float64)
print("pairs:", ir.shape[0], "  size:", ir.shape[1:])


def hp(x, k=5):
    p = np.pad(x, ((0, 0), (k // 2, k // 2), (k // 2, k // 2)), mode="reflect")
    acc = np.zeros_like(x)
    for i in range(k):
        for j in range(k):
            acc += p[:, i:i + x.shape[1], j:j + x.shape[2]]
    return x - acc / (k * k)


def cw(a, b):
    a = a.ravel(); b = b.ravel()
    if a.std() < 1e-9 or b.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


g = [cw(ir[i], vs[i]) for i in range(ir.shape[0])]
hi = hp(ir); hv = hp(vs)
h = [cw(hi[i], hv[i]) for i in range(ir.shape[0])]
print("")
print("global  corr(IR, VIS)          = %+.3f" % np.nanmean(g))
print("detail  corr(highpass IR, highpass VIS) = %+.3f" % np.nanmean(h))
print("")
print("mean intensity   IR %.3f   VIS %.3f" % (ir.mean(), vs.mean()))
print("global std       IR %.3f   VIS %.3f" % (ir.std(), vs.std()))
print("detail-band std  IR %.4f   VIS %.4f" % (hi.std(), hv.std()))

# which modality has more local contrast, per pixel
gi = np.abs(hi); gv = np.abs(hv)
frac_v = float((gv > gi).mean())
print("fraction of pixels where VIS carries more detail energy: %.1f%%" % (100 * frac_v))
print("per-image spread of that fraction: sd %.1f%%"
      % (100 * np.std([float((np.abs(hv[i]) > np.abs(hi[i])).mean()) for i in range(ir.shape[0])])))


def unfold5(x, k=5):
    p = np.pad(x, ((0, 0), (k // 2, k // 2), (k // 2, k // 2)), mode="reflect")
    out = []
    for i in range(k):
        for j in range(k):
            out.append(p[:, i:i + x.shape[1], j:j + x.shape[2]])
    return np.stack(out, -1)


def ridge_r2(X, Y, lam=1e-3):
    X = X.reshape(-1, X.shape[-1])
    Y = Y.reshape(-1, 1)
    Xm = X.mean(0, keepdims=True); Ym = Y.mean(0, keepdims=True)
    Xc = X - Xm; Yc = Y - Ym
    A = Xc.T @ Xc + lam * np.trace(Xc.T @ Xc) / X.shape[1] * np.eye(X.shape[1])
    W = np.linalg.solve(A, Xc.T @ Yc)
    pred = Xc @ W
    return float(1 - ((Yc - pred) ** 2).sum() / ((Yc ** 2).sum() + 1e-12))


sub = slice(0, 40)
print("")
print("cross-modal predictability (ridge, 5x5 neighbourhood):")
print("  VIS centre from IR patch  R2 = %+.3f" % ridge_r2(unfold5(ir[sub]), vs[sub]))
print("  IR  centre from VIS patch R2 = %+.3f" % ridge_r2(unfold5(vs[sub]), ir[sub]))