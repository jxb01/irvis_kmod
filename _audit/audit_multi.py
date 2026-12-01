"""Same operator x metric audit on TNO and RoadScene."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, r'D:/cp_dan/irvis_kmod')
sys.path.insert(0, r'D:/cp_dan/irvis_kmod/_audit')
os.chdir(r'D:/cp_dan/irvis_kmod')
import metrics as M
import metrics_ext as X
import multi
from audit_zoo import OPS, COLS


def run(name, n_lim=0):
    t0 = time.time()
    ev = multi.build(name, 256, 320, n_lim)
    n = ev['ir'].shape[0]
    print('[%s] %d pairs 256x320' % (name, n), flush=True)
    acc = {nm: {k: [] for k in COLS} for nm, _ in OPS}
    rng = np.random.default_rng(11)
    for i in range(n):
        a, b = ev['ir'][i], ev['vs'][i]
        fm = M.FusionMetrics(a, b)
        ha, hb = M.entropy(a), M.entropy(b)
        for nm, fn in OPS:
            if fn is None:
                f = np.where(rng.random(a.shape) < 0.5, a, b)
            else:
                f = fn(a, b)
            f = np.clip(np.asarray(f, np.float64), 0.0, 1.0)
            mv = fm(f)
            row = acc[nm]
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
        if i % 5 == 0:
            print('  %d/%d %.0fs' % (i + 1, n, time.time() - t0), flush=True)
    mean = {nm: {k: float(np.mean(v[k])) for k in COLS} for nm, v in acc.items()}
    best = {k: max(mean, key=lambda z: mean[z][k]) for k in COLS}
    print('')
    hdr = '%-19s' % (name + ' / operator') + ''.join('%9s' % c for c in COLS)
    print(hdr); print('-' * len(hdr))
    for nm, _ in OPS:
        line = '%-19s' % nm
        for k in COLS:
            line += '%8.3f' % mean[nm][k] + ('*' if best[k] == nm else ' ')
        print(line)
    print('')
    for k in COLS:
        order = sorted(mean, key=lambda z: -mean[z][k])
        print('  %-9s winner %-18s %8.4f   runner-up %s' % (k, order[0], mean[order[0]][k], order[1]))
    print('[%s] total %.0fs' % (name, time.time() - t0), flush=True)
    return {'n': n, 'mean': mean, 'best': best}


if __name__ == '__main__':
    out = {}
    for nm in ('TNO', 'RoadScene'):
        out[nm] = run(nm)
    json.dump(out, open(r'D:/cp_dan/irvis_kmod/_audit/multi.json', 'w'), indent=1)
    print('saved multi.json')