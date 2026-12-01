import torch
import diffmetrics as D

torch.manual_seed(0)
a = torch.rand(4, 1, 48, 48)
b = torch.rand(4, 1, 48, 48)
f = torch.rand(4, 1, 48, 48, requires_grad=True)
s = D.metric_score(a, b, f)
s.backward()
print("score", round(float(s), 4))
print("grad nonzero:", bool(f.grad.abs().mean().item() > 0))
print("d_ssim(f,f)", round(float(D.d_ssim(f, f.detach())), 4))
print("d_qabf(a,a,a)", round(float(D.d_qabf(a, a, a)), 4))
print("d_vif(a,a)", round(float(D.d_vif(a, a)), 4))
print("d_mi(a,a) vs H:", round(float(D.d_mi(a, a)), 3))

# does the score rise when F is a better fusion?
for name, g in [("F=IR", a), ("F=VIS", b), ("F=max", torch.maximum(a, b)), ("F=noise", torch.rand(4,1,48,48))]:
    print("  %-8s score=%+.4f" % (name, float(D.metric_score(a, b, g))))