"""Conv(x; K + sum_j c_j A_j) == Conv(x; K) + sum_j c_j * Conv(x; A_j).

This is why kmod with J basis filters is *exactly* full-rank kernel modulation for a
J-dimensional context, and why it costs J extra convolutions.
"""
import torch
import torch.nn.functional as F

torch.manual_seed(0)
B, Cin, Cout, k, J, H, W = 2, 6, 5, 3, 4, 9, 9
h = torch.randn(B, Cin, H, W)
K = torch.randn(Cout, Cin, k, k)
A = torch.randn(J, Cout, Cin, k, k)
c = torch.randn(B, J, H, W)          # per-pixel context coefficients

hp = F.pad(h, (1, 1, 1, 1))
y_mix = F.conv2d(hp, K)
for j in range(J):
    y_mix = y_mix + c[:, j:j + 1] * F.conv2d(hp, A[j])

# per-pixel kernel path: build K_eff(p) explicitly and do the matmul
hu = F.unfold(h, k, padding=1)                                  # (B, Cin*k*k, L)
Ke = K.reshape(Cout, -1)[None, :, :, None] + torch.einsum(
    "bjp,joc->bocp", c.reshape(B, J, H * W), A.reshape(J, Cout, -1))
y_full = torch.einsum("bocp,bcp->bop", Ke, hu).reshape(B, Cout, H, W)

d = (y_mix - y_full).abs().max().item()
print("max |mixture - per-pixel kernel| = %.3e" % d)
assert d < 1e-4, "the identity does not hold"
print("OK: kernel modulation from a %d-dim context == a mixture of %d convolutions" % (J, J))
print("extra parameters vs one conv: %d -> %d (x%.1f)" % (
    K.numel(), K.numel() + A.numel(), (K.numel() + A.numel()) / K.numel()))