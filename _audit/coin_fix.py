"""Recompute the 'coin flip' row as a real selector: F = where(mask, IR, VIS)."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, r'D:/cp_dan/irvis_kmod')
sys.path.insert(0, r'D:/cp_dan/irvis_kmod/_audit')
os.chdir(r'D:/cp_dan/irvis_kmod')
import realdata, metrics as M
import metrics_ext as X

COLS = ('EN', 'SD', 'SF', 'AG', 'PSNR', 'SSIM', 'MS-SSIM', 'CC', 'SCD', 'FMI',
        'MI', 'NMI', 'NCIEblk', 'NCIE', 'Qabf', 'Qp', 'Qy', 'VIF')

t0 = time.time()
ev = realdata.build_data(96, 256, 320, False, 999123)
rng = np.random.default_rng(7)
acc = {k: [] for k in COLS}
noise = {k: [] for k in COLS}
for i in range(96):
    a, b = ev['ir'][i], ev['vs'][i]
    fm = M.FusionMetrics(a, b)
    ha, hb = M.entropy(a), M.entropy(b)
    mask = rng.random(a.shape) < 0.5
    for tag, f in (('sel', np.where(mask, a, b)), ('noise', mask.astype(np.float64))):
        d = acc if tag == 'sel' else noise
        mv = fm(f)
        d['EN'].append(X.en(f)); d['SD'].append(X.sd(f))
        d['SF'].append(X.sf(f)); d['AG'].append(X.ag(f))
        d['PSNR'].append(X.psnr(a, b, f)); d['SSIM'].append(X.ssim_f(a, b, f))
        d['MS-SSIM'].append(X.msssim(a, b, f))
        d['CC'].append(X.cc(a, b, f)); d['SCD'].append(X.scd(a, b, f))
        d['FMI'].append(X.fmi_grad(a, b, f))
        d['MI'].append(mv['MI']); d['NMI'].append(mv['MI'] / max(ha + hb, 1e-9))
        d['NCIEblk'].append(mv['NCIE']); d['NCIE'].append(X.ncie(a, b, f))
        d['Qabf'].append(mv['Qabf']); d['Qp'].append(mv['Qp'])
        d['Qy'].append(mv['Qy']); d['VIF'].append(mv['VIF'])
    if i % 16 == 0:
        print('  %d/96 %.0fs' % (i + 1, time.time() - t0), flush=True)
sel = {k: float(np.mean(v)) for k, v in acc.items()}
ns = {k: float(np.mean(v)) for k, v in noise.items()}
print('')
print('%-19s' % 'operator' + ''.join('%9s' % c for c in COLS))
print('%-19s' % 'coin select' + ''.join('%8.3f ' % sel[c] for c in COLS))
print('%-19s' % 'binary noise' + ''.join('%8.3f ' % ns[c] for c in COLS))
j = json.load(open(r'D:/cp_dan/irvis_kmod/_audit/zoo.json'))
j['mean']['coin flip'] = sel
j['mean']['binary noise'] = ns
j['best'] = {c: max(j['mean'], key=lambda n: j['mean'][n][c]) for c in COLS}
json.dump(j, open(r'D:/cp_dan/irvis_kmod/_audit/zoo2.json', 'w'), indent=1)
print('')
for c in COLS:
    order = sorted(j['mean'], key=lambda n: -j['mean'][n][c])
    print('  %-9s %-19s %8.4f   runner-up %s' % (c, order[0], j['mean'][order[0]][c], order[1]))
print('total %.0fs' % (time.time() - t0))