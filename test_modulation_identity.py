"""Is the kernel modulation anything more than one convolution, or than depth?

Fact 1 (exact).  If the coefficients c are constant over space,

    base(h) + sum_j c_j * conv(h; A_j)  ==  conv(h; K + sum_j c_j A_j)

because a sum of convolutions with equal stride is one convolution.  A constant
modulation therefore adds ZERO expressivity over a single convolution layer.

Fact 2.  With per-pixel c the identity fails.  How much of the modulation the
spatial mean carries decides whether the per-pixel part does any work.

Fact 3 (structural).  Depth INSIDE a branch cannot replace the modulation: those
layers never see the other modality.  Depth can only substitute after fusion.
bench_fusion tests that with `post` blocks.
"""
import torch
import torch.nn.functional as F

torch.manual_seed(0)
Cin, Cout, k, J, H, W, B = 12, 12, 3, 4, 32, 32, 4
h = torch.randn(B, Cin, H, W)
K = torch.randn(Cout, Cin, k, k)
A = torch.randn(J, Cout, Cin, k, k)
base = F.conv2d(h, K, padding=1)


def mod(c):
    y = 0.0
    for j in range(J):
        cj = c[j] if c.dim() == 1 else c[:, j:j + 1]
        y = y + cj * F.conv2d(h, A[j], padding=1)
    return y


print("Fact 1: constant coefficients")
c0 = torch.randn(J)
merged = K + torch.einsum("j,jocmn->ocmn", c0, A)
y_one = F.conv2d(h, merged, padding=1)
y_mix = base + mod(c0)
rel = ((y_mix - y_one).norm() / y_one.norm()).item()
print("  relative error between sum-of-J-convs and one merged conv = %.2e" % rel)
print("  -> constant modulation IS exactly one convolution:", rel < 1e-5)

print("")
print("Fact 2: per-pixel coefficients")
c = torch.randn(B, J, H, W)
cm = c.mean(dim=(2, 3), keepdim=True).expand_as(c)
m_full, m_mean = mod(c), mod(cm)
print("  ||mod(c) - mod(mean c)|| / ||mod(c)||        = %.4f"
      % ((m_full - m_mean).norm() / m_full.norm()).item())
print("  ||mod(mean c)|| / ||mod(c)||   (share in mean) = %.4f"
      % (m_mean.norm() / m_full.norm()).item())
mod_perp = m_full - m_mean
print("  cos(mod(mean c), per-pixel residual)          = %+.4f"
      % float((m_mean * mod_perp).sum() / (m_mean.norm() * mod_perp.norm() + 1e-9)))

print("")
print("  best single conv per image (kernel merged at mean c):")
errs = []
for b in range(B):
    mb = K + torch.einsum("j,jocmn->ocmn", cm[b, :, 0, 0], A)
    yb = F.conv2d(h[b:b + 1], mb, padding=1)
    errs.append(((yb - (base[b:b + 1] + m_full[b:b + 1])).norm()
                 / (base[b:b + 1] + m_full[b:b + 1]).norm()).item())
print("    relative error of a single per-image conv = %.4f (mean over batch)" % (sum(errs) / len(errs)))