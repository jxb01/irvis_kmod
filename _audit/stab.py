"""Is MI well-defined here?  Rank the same operators under different bin counts."""
import os, sys, time
import numpy as np
sys.path.insert(0, r'D:/cp_dan/irvis_kmod')
sys.path.insert(0, r'D:/cp_dan/irvis_kmod/_audit')
os.chdir(r'D:/cp_dan/irvis_kmod')
import realdata
from metrics import mi
from audit_baselines import op_wta_var, op_lp_maxabs
from scipy.ndimage import uniform_filter

box = lambda x, k=5: uniform_filter(x, size=k, mode='reflect')
hp = lambda x, k=5: x - box(x, k)
OPS = {
    'max': lambda a, b: np.maximum(a, b),
    'min': lambda a, b: np.minimum(a, b),
    'mean': lambda a, b: 0.5 * (a + b),
    'gmean': lambda a, b: np.sqrt(a * b),
    'wta': op_wta_var,
    'lp': op_lp_maxabs,
    'max+ush1': lambda a, b: np.clip(np.maximum(a, b) + 1.0 * (hp(a) + hp(b)), 1e-4, 1 - 1e-4),
    'max+ush2': lambda a, b: np.clip(np.maximum(a, b) + 2.0 * (hp(a) + hp(b)), 1e-4, 1 - 1e-4),
}
ev = realdata.build_data(96, 256, 320, False, 999123)
BINS = (16, 32, 64, 128, 256, 512)
res = {n: {k: [] for k in BINS} for n in OPS}
t0 = time.time()
for i in range(96):
    a, b = ev['ir'][i], ev['vs'][i]
    for n, fn in OPS.items():
        f = np.clip(fn(a, b), 0, 1)
        for k in BINS:
            res[n][k].append(mi(f, a, k) + mi(f, b, k))
print('%-9s' % 'op' + ''.join('%9s' % ('b=%d' % k) for k in BINS))
for n in OPS:
    print('%-9s' % n + ''.join('%9.3f' % np.mean(res[n][k]) for k in BINS))
print('')
for k in BINS:
    order = sorted(OPS, key=lambda n: -np.mean(res[n][k]))
    print('  bins=%-4d winner=%-8s (%.3f)  last=%s (%.3f)'
          % (k, order[0], np.mean(res[order[0]][k]), order[-1], np.mean(res[order[-1]][k])))
print('')
pert = []
rng = np.random.default_rng(3)
for i in range(48):
    a, b = ev['ir'][i], ev['vs'][i]
    f = np.maximum(a, b)
    e = 1e-3 * rng.uniform(-0.5, 0.5, f.shape)
    pert.append(mi(f + e, a, 256) + mi(f + e, b, 256) - (mi(f, a, 256) + mi(f, b, 256)))
print('MI(max) vs MI(max + noise of amplitude 1e-3):  mean |delta| = %.3f bits, max |delta| = %.3f'
      % (np.abs(pert).mean(), np.abs(pert).max()))
print('total %.0fs' % (time.time() - t0))