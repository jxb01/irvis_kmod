"""Standard IR/VIS fusion metrics.  Images are float arrays in [0, 1].

Provenance is stated per function, because these names hide several variants.

  canonical      MI     joint-histogram mutual information, 256 bins
                 Qabf   Xydeas & Petrovic 2000, Sobel, published constants
                 VIF    Sheikh & Bovik pixel-domain VIF, sigma_nsq = 2
                 Qy     SSIM based, local-variance weighted (Yang-style)
  best effort    Qp     phase congruency (Kovesi log-Gabor) as the edge strength
                        inside the Qabf preservation model
  NOT canonical  NCIE   block mean normalised MI.  Several incompatible NCIE
                        definitions circulate; this is a stand-in that ranks arms
                        consistently but will NOT match another toolbox.

At 48x48 a 4-scale VIF cannot be evaluated (the 17-tap window plus two
subsamplings runs out of pixels), so `vif_single` uses as many scales as the
patch supports and reports how many.  That is consistent across arms, but the
absolute value is not comparable to a 4-scale VIF on full-size images.
"""
import numpy as np

try:
    from scipy.signal import convolve2d as _c2d
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False

EPS = 1e-12


def _clip01(x):
    return np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)


def _hist1(x, bins):
    h, _ = np.histogram(x, bins=bins, range=(0.0, 1.0))
    p = h.astype(np.float64)
    return p / max(p.sum(), EPS)


def entropy(x, bins=256):
    p = _hist1(x, bins)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def mi(a, b, bins=256):
    h, _, _ = np.histogram2d(a.ravel(), b.ravel(), bins=bins,
                             range=[[0.0, 1.0], [0.0, 1.0]])
    pj = h.astype(np.float64)
    pj /= max(pj.sum(), EPS)
    pa = pj.sum(1)
    pb = pj.sum(0)
    nz = pj > 0
    return float((pj[nz] * np.log2(pj[nz] / np.outer(pa, pb)[nz])).sum())


def nmi_blocks(a, b, grid=4, bins=16):
    """Mean normalised MI over a grid of blocks.  Stand-in for NCIE (see header)."""
    H, W = a.shape
    hs, ws = H // grid, W // grid
    vals = []
    for i in range(grid):
        for j in range(grid):
            pa = a[i * hs:(i + 1) * hs, j * ws:(j + 1) * ws]
            pb = b[i * hs:(i + 1) * hs, j * ws:(j + 1) * ws]
            ha, hb = entropy(pa, bins), entropy(pb, bins)
            vals.append(2.0 * mi(pa, pb, bins) / max(ha + hb, EPS))
    return float(np.mean(vals))


def _sobel(x):
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    ky = kx.T
    xp = np.pad(x, 1, mode="reflect")
    if _HAVE_SCIPY:
        gx = _c2d(xp, kx, mode="valid")
        gy = _c2d(xp, ky, mode="valid")
    else:
        from numpy.lib.stride_tricks import sliding_window_view
        win = sliding_window_view(xp, (3, 3))
        gx = (win * kx).sum(axis=(-1, -2))
        gy = (win * ky).sum(axis=(-1, -2))
    return gx, gy


def _edge(x):
    gx, gy = _sobel(x)
    return np.sqrt(gx * gx + gy * gy), np.arctan2(gy, gx)


_G_G, _K_G, _S_G = 0.9994, -15.0, 0.5
# Orientation term: Dalpha = 0 means identical orientation and must score ~Gamma_A.
# With the difference inside the sigmoid that requires a POSITIVE kappa (sigma_A = 0.8 rad
# is then the half point, which is what the published constant means).
_G_A, _K_A, _S_A = 0.9879, 22.0, 0.8


def _sig(x, g, k, s):
    return g / (1.0 + np.exp(np.clip(k * (x - s), -60.0, 60.0)))


def _preserve(g_src, a_src, g_fus, a_fus):
    s = np.where(g_src > g_fus, g_fus / np.maximum(g_src, EPS),
                 g_src / np.maximum(g_fus, EPS))
    da = np.abs(a_src - a_fus)
    da = np.where(da > np.pi / 2.0, np.pi - da, da)
    return _sig(s, _G_G, _K_G, _S_G) * _sig(da, _G_A, _K_A, _S_A)


def qabf(a, b, f):
    ga, aa = _edge(a)
    gb, ab = _edge(b)
    gf, af = _edge(f)
    qa = _preserve(ga, aa, gf, af)
    qb = _preserve(gb, ab, gf, af)
    return float((qa * ga + qb * gb).sum() / max((ga + gb).sum(), EPS))


def _loggabor(H, W, nscale=4, norient=4, min_wave=3.0, mult=2.0,
              sigma_onf=0.55, dtheta=0.4):
    y, x = np.mgrid[0:H, 0:W].astype(np.float64)
    y = (y - H / 2.0) / H
    x = (x - W / 2.0) / W
    radius = np.sqrt(x * x + y * y)
    radius[H // 2, W // 2] = 1.0
    theta = np.arctan2(y, x)
    out = []
    for s in range(nscale):
        fo = 1.0 / (min_wave * mult ** s)
        rad = np.exp(-(np.log(radius / fo) ** 2) / (2.0 * np.log(sigma_onf) ** 2))
        rad[H // 2, W // 2] = 0.0
        for o in range(norient):
            ang = o * np.pi / norient
            ds = np.sin(theta) * np.cos(ang) - np.cos(theta) * np.sin(ang)
            dc = np.cos(theta) * np.cos(ang) + np.sin(theta) * np.sin(ang)
            dth = np.abs(np.arctan2(ds, dc))
            dth = np.minimum(dth, np.pi - dth)
            g = rad * np.exp(-(dth ** 2) / (2.0 * dtheta ** 2))
            out.append((s, o, np.fft.ifftshift(g)))
    return out


def phase_congruency(x, nscale=4, norient=4):
    H, W = x.shape
    F = np.fft.fft2(x)
    re = np.zeros((norient, H, W), dtype=np.complex128)
    amp = np.zeros((norient, H, W), dtype=np.float64)
    for _, o, g in _loggabor(H, W, nscale, norient):
        r = np.fft.ifft2(F * g)
        re[o] += r
        amp[o] += np.abs(r)
    num = np.sqrt(re.real ** 2 + re.imag ** 2).sum(axis=0)
    return num / (amp.sum(axis=(0, 1)) + 1e-4)


def qp(a, b, f, pa=None, pb=None):
    """Phase-congruency strength inside the Qabf preservation model."""
    if pa is None:
        pa = phase_congruency(a)
    if pb is None:
        pb = phase_congruency(b)
    pf = phase_congruency(f)
    _, aa = _edge(a)
    _, ab = _edge(b)
    _, af = _edge(f)
    qa = _preserve(pa, aa, pf, af)
    qb = _preserve(pb, ab, pf, af)
    return float((qa * pa + qb * pb).sum() / max((pa + pb).sum(), EPS))


def _gauss(n, sd):
    t = np.arange(n, dtype=np.float64) - (n - 1) / 2.0
    g = np.exp(-0.5 * (t / sd) ** 2)
    return g / g.sum()


def _filt_valid(x, k):
    r = (len(k) - 1) // 2
    if r == 0:
        return x.copy()
    if _HAVE_SCIPY:
        return _c2d(x, np.outer(k, k), mode="valid")
    p = np.pad(x, r, mode="reflect")
    a = np.zeros_like(x)
    for i, ki in enumerate(k):
        a += ki * p[i:i + x.shape[0], :]
    p2 = np.pad(a, ((0, 0), (r, r)), mode="reflect")
    out = np.zeros_like(x)
    for i, ki in enumerate(k):
        out += ki * p2[:, i:i + x.shape[1]]
    return out


def ssim_map(x, y, n=11, sd=1.5, L=1.0):
    k = _gauss(n, sd)
    c1, c2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    mx = _filt_valid(x, k)
    my = _filt_valid(y, k)
    sxx = _filt_valid(x * x, k) - mx ** 2
    syy = _filt_valid(y * y, k) - my ** 2
    sxy = _filt_valid(x * y, k) - mx * my
    num = (2.0 * mx * my + c1) * (2.0 * sxy + c2)
    den = (mx ** 2 + my ** 2 + c1) * (sxx + syy + c2)
    return num / den


def local_var(x, n=11, sd=1.5):
    k = _gauss(n, sd)
    return np.maximum(_filt_valid(x * x, k) - _filt_valid(x, k) ** 2, 0.0)


def qy(a, b, f, va=None, vb=None):
    """SSIM based, weighted by the local variance of each source (Yang-style)."""
    saf = ssim_map(a, f)
    sbf = ssim_map(b, f)
    if va is None:
        va = local_var(a)
    if vb is None:
        vb = local_var(b)
    h = min(saf.shape[0], va.shape[0])
    w = min(saf.shape[1], va.shape[1])
    ca, cb = va[:h, :w], vb[:h, :w]
    num = (ca * saf[:h, :w] + cb * sbf[:h, :w]).sum()
    return float(num / max((ca + cb).sum(), EPS))


def vif_single(ref, dist, max_scales=4):
    """Sheikh & Bovik pixel-domain VIF, sigma_nsq = 2, as many scales as fit."""
    sigma_nsq = 2.0
    num = 0.0
    den = 0.0
    used = 0
    for scale in range(1, max_scales + 1):
        n = 2 ** (4 - scale + 1) + 1
        if min(ref.shape) < n + 2:
            break
        k = _gauss(n, n / 5.0)
        if scale > 1:
            ref = _filt_valid(ref, k)[::2, ::2]
            dist = _filt_valid(dist, k)[::2, ::2]
            if min(ref.shape) < n + 2:
                break
        mu1 = _filt_valid(ref, k)
        mu2 = _filt_valid(dist, k)
        s1 = _filt_valid(ref * ref, k) - mu1 ** 2
        s2 = _filt_valid(dist * dist, k) - mu2 ** 2
        s12 = _filt_valid(ref * dist, k) - mu1 * mu2
        g = s12 / (s1 + EPS)
        sv = s2 - g * s12
        g = np.where(s1 < EPS, 0.0, g)
        sv = np.where(g < 0.0, s2, sv)
        g = np.maximum(g, 0.0)
        sv = np.where(s2 < EPS, EPS, sv)
        nq = np.log10(1.0 + g * g * s1 / (sv + sigma_nsq) + EPS)
        dq = np.log10(1.0 + s1 / sigma_nsq + EPS)
        m = s1 >= EPS
        if m.any():
            num += float(nq[m].sum())
            den += float(dq[m].sum())
            used += 1
    return float(num / max(den, EPS)), used


def vif(a, b, f):
    va, sa = vif_single(a, f)
    vb, sb = vif_single(b, f)
    return float(va + vb), min(sa, sb)


class FusionMetrics:
    """Precomputes the source-side work once per (IR, VIS) pair."""

    def __init__(self, a, b):
        self.a = _clip01(a)
        self.b = _clip01(b)
        self.pa = phase_congruency(self.a)
        self.pb = phase_congruency(self.b)
        self.va = local_var(self.a)
        self.vb = local_var(self.b)

    def __call__(self, f):
        f = _clip01(f)
        v, _ = vif(self.a, self.b, f)
        return dict(
            MI=mi(f, self.a) + mi(f, self.b),
            NCIE=nmi_blocks(f, self.a) + nmi_blocks(f, self.b),
            Qabf=qabf(self.a, self.b, f),
            Qp=qp(self.a, self.b, f, self.pa, self.pb),
            Qy=qy(self.a, self.b, f, self.va, self.vb),
            VIF=v,
        )