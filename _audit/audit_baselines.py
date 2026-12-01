"""Audit: do trivial pixel-wise operators dominate the six fusion metrics?"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, r'D:/cp_dan/irvis_kmod')
os.chdir(r'D:/cp_dan/irvis_kmod')
import realdata, metrics as M
from scipy.ndimage import uniform_filter

N = 96

def box(x, k=5):
    return uniform_filter(x, size=k, mode='reflect')

def hp(x, k=5):
    return x - box(x, k)

def op_max(a, b): return np.maximum(a, b)
def op_min(a, b): return np.minimum(a, b)
def op_mean(a, b): return 0.5 * (a + b)
def op_gmean(a, b): return np.sqrt(np.clip(a, 0, 1) * np.clip(b, 0, 1))

def op_max_unsharp(a, b, lam=1.0):
    return np.clip(np.maximum(a, b) + lam * (hp(a) + hp(b)), 1e-4, 1 - 1e-4)

def op_wta_var(a, b, k=5):
    va = box(a * a, k) - box(a, k) ** 2
    vb = box(b * b, k) - box(b, k) ** 2
    m = (va >= vb).astype(np.float64)
    return a * m + b * (1.0 - m)

def _pyr(x, levels):
    g = [x]
    for _ in range(levels):
        g.append(box(g[-1], 3)[::2, ::2])
    return g

def op_lp_maxabs(a, b, levels=3):
    ga, gb = _pyr(a, levels), _pyr(b, levels)
    up = lambda x, s: np.repeat(np.repeat(x, 2, 0), 2, 1)[:s[0], :s[1]]
    fa = ga[-1] * 0 + 0.5 * (ga[-1] + gb[-1])
    cur = fa
    for lv in range(levels - 1, -1, -1):
        la = ga[lv] - up(ga[lv + 1], ga[lv].shape)
        lb = gb[lv] - up(gb[lv + 1], gb[lv].shape)
        f = np.where(np.abs(la) >= np.abs(lb), la, lb)
        cur = up(cur, ga[lv].shape) + f
    return np.clip(cur, 1e-4, 1 - 1e-4)

OPS = [
    ('max(IR,VIS)',        op_max),
    ('min(IR,VIS)',        op_min),
    ('mean',               op_mean),
    ('geometric mean',     op_gmean),
    ('max+unsharp lam=1',  lambda a, b: op_max_unsharp(a, b, 1.0)),
    ('max+unsharp lam=2',  lambda a, b: op_max_unsharp(a, b, 2.0)),
    ('WTA local variance', op_wta_var),
    ('Laplacian max-abs',  op_lp_maxabs),
]

def ncc_cubic(x, y):
    x = (x - x.mean()) / (x.std() + 1e-12)
    X = np.stack([np.ones_like(x), x, x * x, x * x * x], 1)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    fit = X @ coef
    ss_res = float(((y - fit) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / max(ss_tot, 1e-12)

def ncie_canonical(a, b, f):
    """Wang-Bovik nonlinear correlation information entropy, 3 variables."""
    imgs = [a.ravel(), b.ravel(), f.ravel()]
    R = np.eye(3)
    for i in range(3):
        for j in range(i + 1, 3):
            c = ncc_cubic(imgs[i], imgs[j])
            R[i, j] = R[j, i] = c
    lam = np.linalg.eigvalsh(R)
    p = np.clip(lam, 1e-12, None) / 3.0
    p = p / p.sum()
    return float(1.0 + (p * np.log(p) / np.log(3.0)).sum())

def main():
    t0 = time.time()
    ev = realdata.build_data(N, 256, 320, False, 999123)
    print('[data] %d pairs 256x320  %.1fs' % (N, time.time() - t0), flush=True)
    rows = {name: {k: [] for k in ('MI', 'NMI', 'NCIE_block', 'NCIE', 'Qabf', 'Qp', 'Qy', 'VIF')} for name, _ in OPS}
    for i in range(N):
        a, b = ev['ir'][i], ev['vs'][i]
        fm = M.FusionMetrics(a, b)
        ha = M.entropy(a); hb = M.entropy(b)
        for name, fn in OPS:
            f = np.clip(fn(a, b), 0.0, 1.0)
            mv = fm(f)
            rows[name]['MI'].append(mv['MI'])
            rows[name]['NMI'].append(mv['MI'] / max(ha + hb, 1e-9))
            rows[name]['NCIE_block'].append(mv['NCIE'])
            rows[name]['NCIE'].append(ncie_canonical(a, b, f))
            rows[name]['Qabf'].append(mv['Qabf'])
            rows[name]['Qp'].append(mv['Qp'])
            rows[name]['Qy'].append(mv['Qy'])
            rows[name]['VIF'].append(mv['VIF'])
        if i % 8 == 0:
            print('  %d/%d  %.0fs' % (i + 1, N, time.time() - t0), flush=True)
    cols = ('MI', 'NMI', 'NCIE_block', 'NCIE', 'Qabf', 'Qp', 'Qy', 'VIF')
    mean = {n: {k: float(np.mean(v[k])) for k in cols} for n, v in rows.items()}
    best = {k: max(mean, key=lambda n: mean[n][k]) for k in cols}
    print('')
    hdr = '%-20s' % 'operator' + ''.join('%11s' % c for c in cols)
    print(hdr); print('-' * len(hdr))
    for name, _ in OPS:
        line = '%-20s' % name
        for k in cols:
            line += '%10.3f ' % mean[name][k] + ('*' if best[k] == name else ' ')
        print(line)
    print('')
    for k in cols:
        print('  %-11s best = %s (%.4f)' % (k, best[k], mean[best[k]][k]))
    json.dump({'n': N, 'mean': mean, 'best': best},
              open(r'D:/cp_dan/irvis_kmod/_audit/baselines.json', 'w'), indent=1)
    print('total %.0fs' % (time.time() - t0))

if __name__ == '__main__':
    main()