import json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

j = json.load(open(r'D:/cp_dan/irvis_kmod/_audit/zoo2.json'))
cols = ['EN', 'SD', 'SF', 'AG', 'PSNR', 'SSIM', 'MS-SSIM', 'CC', 'SCD', 'FMI',
        'MI', 'NMI', 'NCIEblk', 'NCIE', 'Qabf', 'Qp', 'Qy', 'VIF']
opp = ['max(IR,VIS)', 'min(IR,VIS)', 'mean', 'geometric mean', 'coin flip',
       'WTA local var', 'Laplacian max-abs', 'max+unsharp l=1', 'max+unsharp l=2',
       'binary noise']
M = np.array([[j['mean'][o][c] for c in cols] for o in opp])
Z = (M - M.min(0)) / (M.max(0) - M.min(0) + 1e-12)

fig, ax = plt.subplots(figsize=(15.5, 5.9))
im = ax.imshow(Z, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=45, ha='right', fontsize=10)
ax.set_yticks(range(len(opp))); ax.set_yticklabels(opp, fontsize=10)
for i in range(len(opp)):
    for k in range(len(cols)):
        v = M[i, k]
        txt = ('%.2f' % v) if v < 10 else ('%.1f' % v)
        ax.text(k, i, txt, ha='center', va='center', fontsize=7.6,
                color='black' if Z[i, k] > 0.28 else 'white')
for k in range(len(cols)):
    i = int(np.argmax(M[:, k]))
    ax.add_patch(plt.Rectangle((k - 0.5, i - 0.5), 1, 1, fill=False, ec='blue', lw=2.2))
ax.axhline(8.5, color='k', lw=0.8, ls=':')
ax.set_title('Every column peaks on a different row: 18 IVIF metrics vs training-free operators\n'

             '96 FLIR-aligned pairs, 256x320; colour = min-max within each metric; blue box = best of that column',
             fontsize=11)
fig.colorbar(im, ax=ax, fraction=0.015, pad=0.01, label='within-metric rank')
fig.tight_layout()
fig.savefig(r'D:/cp_dan/irvis_kmod/_audit/metric_zoo_heat.png', dpi=140, bbox_inches='tight')
print('ok')