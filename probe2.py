"""Where does the 2.5 s/step go?  Compare three local-attention implementations."""
import time
import torch
import torch.nn.functional as F

torch.set_num_threads(6)
B, d, H, W = 24, 8, 48, 48
w = 7
r = w // 2
kk = w * w


def via_unfold(q, k, v):
    p = r
    ku = F.unfold(k, w, padding=p).view(B, d, kk, H * W)
    vu = F.unfold(v, w, padding=p).view(B, d, kk, H * W)
    qf = q.reshape(B, d, H * W)
    logits = torch.einsum("bdp,bdkp->bpk", qf, ku) * (d ** -0.5)
    a = logits.softmax(dim=-1)
    return torch.einsum("bpk,bdkp->bdp", a, vu).view(B, d, H, W)


def via_bmm(q, k, v):
    p = r
    ku = F.unfold(k, w, padding=p).view(B, d, kk, H * W)
    vu = F.unfold(v, w, padding=p).view(B, d, kk, H * W)
    qf = q.reshape(B, d, H * W)
    logits = torch.bmm(ku.permute(0, 2, 3, 1).reshape(B, kk, -1),
                       qf.permute(0, 2, 1).reshape(B, d, -1).transpose(1, 2))
    # logits: (B, kk, ?) -> need per-pixel dot; fall back if shapes disagree
    raise RuntimeError("unused")


def via_loop(q, k, v):
    kp = F.pad(k, (r, r, r, r))
    vp = F.pad(v, (r, r, r, r))
    logs = []
    for i in range(w):
        for j in range(w):
            logs.append((q * kp[:, :, i:i + H, j:j + W]).sum(1, keepdim=True))
    L = torch.cat(logs, 1) * (d ** -0.5)
    a = L.softmax(dim=1)
    acc = torch.zeros_like(q)
    idx = 0
    for i in range(w):
        for j in range(w):
            acc = acc + a[:, idx:idx + 1] * vp[:, :, i:i + H, j:j + W]
            idx += 1
    return acc


q = torch.randn(B, d, H, W, requires_grad=True)
k = torch.randn(B, d, H, W, requires_grad=True)
v = torch.randn(B, d, H, W, requires_grad=True)

for name, fn in [("unfold+einsum", via_unfold), ("offset loop", via_loop)]:
    for _ in range(2):
        out = fn(q, k, v)
        out.sum().backward()
    t0 = time.time()
    n = 5
    for _ in range(n):
        out = fn(q, k, v)
        out.sum().backward()
    print("%-16s %7.1f ms/step  peak out=%.1fMB" % (name, (time.time() - t0) / n * 1000, out.numel() * 4 / 1e6))

unf = F.unfold(torch.randn(B, d, H, W), w, padding=r)
t0 = time.time();
for _ in range(5):
    F.unfold(torch.randn(B, d, H, W), w, padding=r)
print("F.unfold alone   %7.1f ms  shape=%s" % ((time.time() - t0) / 5 * 1000, tuple(unf.shape)))