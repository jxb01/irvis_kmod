"""Synthetic IR / visible fusion task with a known latent scene.

Two corrections over the first version, both measured in docs/研究记录.md E20:

  1. the illuminated floor was 0.06, so the visible channel still carried 0.67 of
     the detail correlation in the dark - the two "modalities" were the same signal
     at two gains.  The floor is now 0.01, so detail really does vanish in the dark.
  2. IR carried 0.05*tex, i.e. real detail.  Now 0.01*tex.

After the fix the modalities are genuinely complementary: detail exists only in the
visible channel and only where the scene is lit; object extent exists only in the
infrared channel.

Everything is vectorised over the batch: generating 6000 samples used to take ~6 s
because of per-sample Python loops, now it is a small fraction of that.
"""
import numpy as np

LIT_FLOOR = 0.01
IR_TEX = 0.01


def _fields(rng, n, H, W, beta):
    """n independent unit-variance 1/f fields, one batched FFT."""
    z = rng.normal(size=(n, H, W))
    Z = np.fft.fftn(z, axes=(-2, -1))
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    f = np.sqrt(fy * fy + fx * fx)
    f[0, 0] = 1.0
    amp = f ** (-beta)
    amp[0, 0] = 0.0
    out = np.real(np.fft.ifftn(Z * amp, axes=(-2, -1)))
    out -= out.mean(axis=(1, 2), keepdims=True)
    out /= out.std(axis=(1, 2), keepdims=True) + 1e-12
    return out


def _gk(sigma):
    r = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return (k / k.sum()).astype(np.float32)


def _blur(x, sigma):
    k = _gk(sigma)
    r = k.size // 2
    p = np.pad(x, ((0, 0), (r, r), (0, 0)), mode="reflect")
    out = np.zeros_like(x)
    for i in range(k.size):
        out += k[i] * p[:, i:i + x.shape[1], :]
    p = np.pad(out, ((0, 0), (0, 0), (r, r)), mode="reflect")
    out2 = np.zeros_like(x)
    for i in range(k.size):
        out2 += k[i] * p[:, :, i:i + x.shape[2]]
    return out2


def _warp_batch(img, dy, dx):
    n, H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    sy = np.clip(yy[None] - dy, 0.0, H - 1.0)
    sx = np.clip(xx[None] - dx, 0.0, W - 1.0)
    y0 = np.clip(np.floor(sy).astype(np.int64), 0, H - 2)
    x0 = np.clip(np.floor(sx).astype(np.int64), 0, W - 2)
    wy = sy - y0
    wx = sx - x0
    idx = np.arange(n)[:, None, None]
    a = img[idx, y0, x0]
    b = img[idx, y0, x0 + 1]
    c = img[idx, y0 + 1, x0]
    d = img[idx, y0 + 1, x0 + 1]
    return (a * (1 - wy) * (1 - wx) + b * (1 - wy) * wx
            + c * wy * (1 - wx) + d * wy * wx)


def _ellipse(H, W, cy, cx, ry, rx, th):
    y = np.arange(H)[:, None] - cy
    x = np.arange(W)[None, :] - cx
    ct, st = np.cos(th), np.sin(th)
    u = (x * ct + y * st) / rx
    v = (-x * st + y * ct) / ry
    return (u * u + v * v) <= 1.0


def build_data(n, H, W, misalign, seed, oracle=False):
    rng = np.random.default_rng(seed)
    tex = _fields(rng, n, H, W, 1.2)
    lit0 = _fields(rng, n, H, W, 2.5)
    # cubed so that a real fraction of the frame sits under the noise floor of the
    # visible sensor; a plain tanh keeps every pixel in a narrow mid-range and the
    # "dark" region is only dark relative to its neighbours
    lit = LIT_FLOOR + (1.0 - LIT_FLOOR) * (0.5 + 0.5 * np.tanh(1.6 * lit0)) ** 3

    mask = np.zeros((n, H, W), dtype=np.float64)
    for i in range(n):
        li = lit[i]
        thr = np.quantile(li, 0.3)
        ys, xs = np.where(li < thr)
        if ys.size:
            j = int(rng.integers(ys.size))
            mask[i] = np.maximum(mask[i], _ellipse(
                H, W, float(ys[j]) + rng.uniform(-0.12, 0.12) * H,
                float(xs[j]) + rng.uniform(-0.12, 0.12) * W,
                rng.uniform(0.11, 0.20) * H, rng.uniform(0.11, 0.20) * W,
                rng.uniform(0, np.pi)))
        for _ in range(int(rng.integers(1, 4))):
            mask[i] = np.maximum(mask[i], _ellipse(
                H, W, rng.uniform(0.18, 0.82) * H, rng.uniform(0.18, 0.82) * W,
                rng.uniform(0.09, 0.20) * H, rng.uniform(0.09, 0.20) * W,
                rng.uniform(0, np.pi)))

    alb = 0.60 + 0.40 * tex + 0.25 * mask
    vis = _blur(lit * alb, 0.7) + rng.normal(0.0, 0.035, (n, H, W))
    ir = _blur(0.10 + 0.85 * mask + IR_TEX * tex, 1.2) + rng.normal(0.0, 0.020, (n, H, W))

    dy = np.zeros((n, H, W))
    dx = np.zeros((n, H, W))
    if misalign:
        dy = 1.6 * np.tanh(0.9 * _fields(rng, n, H, W, 2.2))
        dx = 1.6 * np.tanh(0.9 * _fields(rng, n, H, W, 2.2))
        vis = _warp_batch(vis, dy, dx)
        if oracle:
            vis = _warp_batch(vis, -dy, -dx)

    f32 = np.float32
    return dict(tex=tex.astype(f32), mask=mask.astype(f32), lit=lit.astype(f32),
                vs=vis.astype(f32), ir=ir.astype(f32),
                dy=dy.astype(f32), dx=dx.astype(f32))


def make_sample(rng, H, W, misalign, oracle=False):
    d = build_data(1, H, W, misalign, int(rng.integers(1 << 30)), oracle)
    return (d["tex"][0], d["mask"][0], d["lit"][0], d["vs"][0], d["ir"][0],
            d["dy"][0], d["dx"][0])