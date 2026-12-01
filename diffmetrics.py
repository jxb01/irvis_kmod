"""Differentiable surrogates of the fusion metrics, used to train the metric head.

These are smooth re-implementations, not the numpy metrics: a metric trained
through a non-differentiable histogram would have no gradient.  Every term is
scaled to O(1) so the sum has balanced gradients.
"""
import torch
import torch.nn.functional as F


def _gk(n, sd, dev, dt):
    t = torch.arange(n, device=dev, dtype=dt) - (n - 1) / 2.0
    g = torch.exp(-0.5 * (t / sd) ** 2)
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def blur(x, n=11, sd=1.5):
    k = _gk(n, sd, x.device, x.dtype)
    c = x.shape[1]
    return F.conv2d(x, k.expand(c, 1, n, n), padding=n // 2, groups=c)


def ssim_map(x, y, n=11, sd=1.5, L=1.0):
    c1, c2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    mx, my = blur(x, n, sd), blur(y, n, sd)
    sxx = blur(x * x, n, sd) - mx ** 2
    syy = blur(y * y, n, sd) - my ** 2
    sxy = blur(x * y, n, sd) - mx * my
    num = (2 * mx * my + c1) * (2 * sxy + c2)
    den = (mx ** 2 + my ** 2 + c1) * (sxx + syy + c2)
    return num / den


def d_ssim(x, y):
    return ssim_map(x, y).mean()


def _sobel(x):
    kx = x.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
    ky = kx.t()
    c = x.shape[1]
    gx = F.conv2d(x, kx[None, None].expand(c, 1, 3, 3), padding=1, groups=c)
    gy = F.conv2d(x, ky[None, None].expand(c, 1, 3, 3), padding=1, groups=c)
    return gx, gy, torch.sqrt(gx * gx + gy * gy + 1e-8)


def _unit(x):
    gx, gy, g = _sobel(x)
    return gx / (g + 1e-8), gy / (g + 1e-8)


def d_qabf(a, b, f):
    """Strength term = soft min/max ratio, orientation term = cosine agreement."""
    _, _, ga = _sobel(a)
    _, _, gb = _sobel(b)
    _, _, gf = _sobel(f)
    ax, ay = _unit(a)
    bx, by = _unit(b)
    fx, fy = _unit(f)

    def pres(gs, gz, sx, sy, tx, ty):
        r = torch.minimum(gs, gz) / (torch.maximum(gs, gz) + 1e-6)
        strength = 0.9994 / (1.0 + torch.exp(-15.0 * (r - 0.5)))
        cosang = sx * tx + sy * ty
        orient = 0.5 * (cosang + 1.0)
        return strength * orient

    qa = pres(ga, gf, ax, ay, fx, fy)
    qb = pres(gb, gf, bx, by, fx, fy)
    return (qa * ga + qb * gb).sum() / ((ga + gb).sum() + 1e-6)


def d_qy(a, b, f):
    va = torch.relu(blur(a * a) - blur(a) ** 2)
    vb = torch.relu(blur(b * b) - blur(b) ** 2)
    saf = ssim_map(a, f)
    sbf = ssim_map(b, f)
    return ((va * saf + vb * sbf).sum() / ((va + vb).sum() + 1e-6))


def d_vif(ref, dist, n=9, sd=2.0):
    sigma_nsq = 2.0
    mu1, mu2 = blur(ref, n, sd), blur(dist, n, sd)
    s1 = blur(ref * ref, n, sd) - mu1 ** 2
    s2 = blur(dist * dist, n, sd) - mu2 ** 2
    s12 = blur(ref * dist, n, sd) - mu1 * mu2
    g = s12 / (s1 + 1e-8)
    sv = s2 - g * s12
    g = torch.clamp(g, min=0.0)
    sv = torch.clamp(sv, min=1e-8)
    num = torch.log10(1.0 + g * g * s1 / (sv + sigma_nsq) + 1e-8)
    den = torch.log10(1.0 + s1 / sigma_nsq + 1e-8)
    m = (s1 > 1e-8).float()
    return ((num * m).sum() / ((den * m).sum() + 1e-8))


def d_mi(a, b, bins=16):
    def soft(x):
        x = x.reshape(x.shape[0], -1)
        c = (torch.arange(bins, device=x.device, dtype=x.dtype) + 0.5) / bins
        w = torch.exp(-((x.unsqueeze(-1) - c) ** 2) / (2.0 * (1.0 / bins) ** 2))
        return w / (w.sum(-1, keepdim=True) + 1e-8)
    wa, wb = soft(a), soft(b)
    pj = torch.einsum("bni,bnj->bij", wa, wb)
    pj = pj / (pj.sum((1, 2), keepdim=True) + 1e-8)
    pa = pj.sum(2, keepdim=True)
    pb = pj.sum(1, keepdim=True)
    return (pj * torch.log(pj / (pa * pb) + 1e-8)).sum((1, 2)).mean()


def _terms(a, b, f, bins=16):
    return dict(
        mi=d_mi(f, a, bins) + d_mi(f, b, bins),
        qabf=d_qabf(a, b, f),
        qy=d_qy(a, b, f),
        vif=d_vif(a, f) + d_vif(b, f),
    )


def metric_score(a, b, f, bins=16):
    """Higher is better.  Raw weighted sum, kept for reference."""
    t = _terms(a, b, f, bins)
    return t["mi"] + t["qabf"] + t["qy"] + t["vif"]


def metric_score_norm(a, b, f, bins=16):
    """Each surrogate divided by its own value on the trivial solution max(IR,VIS).

    Without this the raw sum is dominated by VIF (two terms of about 1.3 each) and
    a metric-trained head simply learns to amplify contrast: it reaches VIF 2.7
    while MI falls to 3.0 and Qabf to 0.21.  With per-term normalisation every
    metric carries equal weight and the loss becomes "be relatively better than
    max(IR,VIS) on all four", which no single degenerate image can satisfy.
    """
    t = _terms(a, b, f, bins)
    with torch.no_grad():
        r = _terms(a, b, torch.maximum(a, b), bins)
    s = 0.0
    for k in t:
        s = s + t[k] / (r[k].detach() + 1e-6)
    return s / len(t)