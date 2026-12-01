"""The wider IVIF metric zoo, so each one can be tested against trivial operators.

Provenance per function.  Where an exact published variant is long, the name says
'approx' and the formula is written out, so nothing here pretends to be canonical.
"""
import numpy as np
from scipy.ndimage import uniform_filter

import sys, os
sys.path.insert(0, r'D:/cp_dan/irvis_kmod')
from metrics import ssim_map, mi, entropy, _edge

EPS = 1e-12


def _h(x, bins=256):
    h = np.histogram(x, bins=bins, range=(0.0, 1.0))[0].astype(np.float64)
    p = h / max(h.sum(), EPS)
    return p[p > 0]


def en(x):
    """Entropy, 256 bins."""
    p = _h(x)
    return float(-(p * np.log2(p)).sum())


def sd(x):
    """Standard deviation."""
    return float(x.std())


def sf(x):
    """Spatial frequency: row + column + diagonal."""
    rf = np.sqrt(((x[1:, :] - x[:-1, :]) ** 2).mean())
    cf = np.sqrt(((x[:, 1:] - x[:, :-1]) ** 2).mean())
    df = np.sqrt(((x[1:, 1:] - x[:-1, :-1]) ** 2).mean())
    return float(rf + cf + df)


def ag(x):
    """Average gradient (forward differences, half-weighted)."""
    gx = np.abs(np.diff(x, axis=1))[:-1, :]
    gy = np.abs(np.diff(x, axis=0))[:, :-1]
    return float(0.5 * (gx + gy).mean())


def cc(a, b, f):
    """Mean correlation of the fused image with each source."""
    r = lambda x, y: float(np.corrcoef(x.ravel(), y.ravel())[0, 1])
    return 0.5 * (r(a, f) + r(b, f))


def scd(a, b, f):
    """Sum of correlation differences (Aslantas & Bendes)."""
    r = lambda x, y: float(np.corrcoef(x.ravel(), y.ravel())[0, 1])
    return r(f - b, a - b) + r(f - a, b - a)


def ssim_f(a, b, f):
    """Mean SSIM against both sources."""
    return float(0.5 * (ssim_map(a, f).mean() + ssim_map(b, f).mean()))


def _down(x):
    h, w = (x.shape[0] // 2) * 2, (x.shape[1] // 2) * 2
    return 0.25 * (x[0:h:2, 0:w:2] + x[1:h:2, 0:w:2] + x[0:h:2, 1:w:2] + x[1:h:2, 1:w:2])


def _ms(x, y, n=5):
    w = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])[:n]
    w = w / w.sum()
    vals = []
    xx, yy = x.copy(), y.copy()
    for i in range(n):
        vals.append(np.clip(float(ssim_map(xx, yy).mean()), 1e-6, 1.0))
        if i < n - 1:
            xx, yy = _down(xx), _down(yy)
    return float(np.exp((w * np.log(np.array(vals))).sum()))


def msssim(a, b, f):
    """5-scale MS-SSIM, mean over both sources (approximate weighting)."""
    return float(0.5 * (_ms(a, f) + _ms(b, f)))


def psnr(a, b, f):
    """Mean PSNR against both sources, peak 1.0."""
    p = lambda x, y: 10.0 * np.log10(1.0 / max(float(((x - y) ** 2).mean()), 1e-12))
    return float(0.5 * (p(a, f) + p(b, f)))


def nmi(x, y, bins=256):
    hx, hy = entropy(x, bins), entropy(y, bins)
    return float(2.0 * mi(x, y, bins) / max(hx + hy, EPS))


def fmi_grad(a, b, f):
    """FMI on gradient-magnitude features (Haghighat-style, normalised MI)."""
    gm = lambda x: _edge(x)[0]
    ga, gb, gf = gm(a), gm(b), gm(f)
    m = max(ga.max(), gb.max(), gf.max(), EPS)
    ga, gb, gf = ga / m, gb / m, gf / m
    return float(0.5 * (nmi(ga, gf) + nmi(gb, gf)))


def ncc_cubic(x, y):
    x = (x - x.mean()) / (x.std() + EPS)
    X = np.stack([np.ones_like(x), x, x * x, x * x * x], 1)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    fit = X @ coef
    return float(1.0 - ((y - fit) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), EPS))


def ncie(a, b, f):
    """Wang-Bovik nonlinear correlation information entropy, 3 variables, in (0,1]."""
    imgs = [a.ravel(), b.ravel(), f.ravel()]
    R = np.eye(3)
    for i in range(3):
        for j in range(i + 1, 3):
            R[i, j] = R[j, i] = ncc_cubic(imgs[i], imgs[j])
    lam = np.clip(np.linalg.eigvalsh(R), 1e-12, None)
    p = lam / lam.sum()
    return float(1.0 + (p * np.log(p) / np.log(3.0)).sum())