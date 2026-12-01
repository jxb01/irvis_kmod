"""Is every IVIF metric dominated by some trivial pixel-wise operator?"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, r'D:/cp_dan/irvis_kmod')
sys.path.insert(0, r'D:/cp_dan/irvis_kmod/_audit')
os.chdir(r'D:/cp_dan/irvis_kmod')
import realdata, metrics as M
import metrics_ext as X
from scipy.ndimage import uniform_filter

N = 96
box = lambda x, k=5: uniform_filter(x, size=k, mode='reflect')
hp = lambda x, k=5: x - box(x, k)


def op_max(a, b): return np.maximum(a, b)
def op_min(a, b): return np.minimum(a, b)
def op_mean(a, b): return 0.5 * (a + b)
def op_gmean(a, b): return np.sqrt(np.clip(a, 0, 1) * np.clip(b, 0, 1))


def op_max_unsharp(a, b, lam):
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
    cur = 0.5 * (ga[-1] + gb[-1])
    for lv in range(levels - 1, -1, -1):
        la = ga[lv] - up(ga[lv + 1], ga[lv].shape)
        lb = gb[lv] - up(gb[lv + 1], gb[lv].shape)
        cur = up(cur, ga[lv].shape) + np.where(np.abs(la) >= np.abs(lb), la, lb)
    return np.clip(cur, 1e-4, 1 - 1e-4)


OPS = [
    ('max(IR,VIS)',       op_max),
    ('min(IR,VIS)',       op_min),
    ('mean',              op_mean),
    ('geometric mean',    op_gmean),
    ('coin flip',         None),
    ('WTA local var',     op_wta_var),
    ('Laplacian max-abs', op_lp_maxabs),
    ('max+unsharp l=1',   lambda a, b: op_max_unsharp(a, b, 1.0)),
    ('max+unsharp l=2',   lambda a, b: op_max_unsharp(a, b, 2.0)),
]

COLS = ('EN', 'SD', 'SF', 'AG', 'PSNR', 'SSIM', 'MS-SSIM', 'CC', 'SCD', 'FMI',
        'MI', 'NMI', 'NCIEblk', 'NCIE', 'Qabf', 'Qp', 'Qy', 'VIF')


def main():
    t0 = time.time()
    ev = realdata.build_data(N, 256, 320, False, 999123)
    print('[data] %d x 256x320' % N, flush=True)
    acc = {name: {k: [] for k in COLS} for name, _ in OPS}
    rng = np.random.default_rng(7)
    for i in range(N):
        a, b = ev['ir'][i], ev['vs'][i]
        fm = M.FusionMetrics(a, b)
        ha, hb = M.entropy(a), M.entropy(b)
        for name, fn in OPS:
            f = rng.random(a.shape) < 0.5 if fn is None else fn(a, b)
            f = np.clip(f.astype(np.float64) if f.dtype != np.float64 else f, 0.0, 1.0)
            mv = fm(f)
            row = acc[name]
            row['EN'].append(X.en(f)); row['SD'].append(X.sd(f))
            row['SF'].append(X.sf(f)); row['AG'].append(X.ag(f))
            row['PSNR'].append(X.psnr(a, b, f)); row['SSIM'].append(X.ssim_f(a, b, f))
            row['MS-SSIM'].append(X.msssim(a, b, f))
            row['CC'].append(X.cc(a, b, f)); row['SCD'].append(X.scd(a, b, f))
            row['FMI'].append(X.fmi_grad(a, b, f))
            row['MI'].append(mv['MI']); row['NMI'].append(mv['MI'] / max(ha + hb, 1e-9))
            row['NCIEblk'].append(mv['NCIE']); row['NCIE'].append(X.ncie(a, b, f))
            row['Qabf'].append(mv['Qabf']); row['Qp'].append(mv['Qp'])
            row['Qy'].append(mv['Qy']); row['VIF'].append(mv['VIF'])
        if i % 8 == 0:
            print('  %d/%d %.0fs' % (i + 1, N, time.time() - t0), flush=True)
    mean = {n: {k: float(np.mean(v[k])) for k in COLS} for n, v in acc.items()}
    best = {k: max(mean, key=lambda n: mean[n][k]) for k in COLS}
    print('')
    hdr = '%-19s' % 'operator' + ''.join('%9s' % c for c in COLS)
    print(hdr); print('-' * len(hdr))
    for name, _ in OPS:
        line = '%-19s' % name
        for k in COLS:
            line += '%8.3f' % mean[name][k] + ('*' if best[k] == name else ' ')
        print(line)
    print('')
    print('%-11s %-19s %8s   %s' % ('metric', 'winner', 'value', 'runner-up'))
    for k in COLS:
        order = sorted(mean, key=lambda n: -mean[n][k])
        print('%-11s %-19s %8.4f   %s' % (k, order[0], mean[order[0]][k], order[1]))
    json.dump({'n': N, 'mean': mean, 'best': best},
              open(r'D:/cp_dan/irvis_kmod/_audit/zoo.json', 'w'), indent=1)
    print('total %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()