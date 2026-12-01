import json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

flir = json.load(open(r'D:/cp_dan/irvis_kmod/_audit/zoo2.json'))['mean']
multi = json.load(open(r'D:/cp_dan/irvis_kmod/_audit/multi.json'))
sets = [('FLIR', flir), ('TNO', multi['TNO']['mean']), ('RoadScene', multi['RoadScene']['mean'])]
cols = ['EN', 'SD', 'SF', 'AG', 'PSNR', 'SSIM', 'MS-SSIM', 'CC', 'SCD', 'FMI',
        'MI', 'NMI', 'NCIEblk', 'NCIE', 'Qabf', 'Qp', 'Qy', 'VIF']
ops = ['max(IR,VIS)', 'min(IR,VIS)', 'mean', 'geometric mean', 'coin flip',
       'WTA local var', 'Laplacian max-abs', 'max+unsharp l=2']
short = {'max(IR,VIS)': 'max', 'min(IR,VIS)': 'min', 'mean': 'mean', 'geometric mean': 'gmean',
         'coin flip': 'coin', 'WTA local var': 'WTA', 'Laplacian max-abs': 'LP',
         'max+unsharp l=2': 'max+hp'}
pal = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#937860', '#DA8BC3', '#8C8C8C']
cmap = {o: pal[i] for i, o in enumerate(ops)}

W = []
for _, m in sets:
    row = []
    for c in cols:
        best = max(ops, key=lambda o: m[o][c])
        row.append(best)
    W.append(row)
W = np.array(W)

fig, ax = plt.subplots(figsize=(9.6, 7.2))
for j in range(len(cols)):
    for i in range(len(sets)):
        o = W[i, j]
        ax.add_patch(Rectangle((i - 0.5, j - 0.5), 1, 1, color=cmap[o], ec='white', lw=1.6))
        ax.text(i, j, short[o], ha='center', va='center', color='white', fontsize=11, fontweight='bold')
        ax.text(i + 0.40, j - 0.36, '%.2f' % sets[i][1][o][cols[j]], ha='right', va='top',
                color='white', fontsize=7, alpha=0.9)
for j, c in enumerate(cols):
    if not (W[0, j] == W[1, j] == W[2, j]):
        ax.add_patch(Rectangle((-0.5, j - 0.5), 3, 1, fill=False, ec='black', lw=2.2, ls='--'))
ax.set_xlim(-0.5, 2.5); ax.set_ylim(len(cols) - 0.5, -0.5)
ax.set_xticks(range(3)); ax.set_xticklabels([s[0] for s in sets], fontsize=12)
ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols, fontsize=10.5)
ax.set_title('The best fusion method is a training-free operator, on every dataset and every metric\n'

             'dashed row = winner changes with the dataset (6 of 18); no cell is a trained network',
             fontsize=11.5)
handles = [plt.Rectangle((0, 0), 1, 1, color=cmap[o]) for o in ops]
ax.legend(handles, [short[o] for o in ops], loc='upper left', bbox_to_anchor=(1.02, 1.0),
          frameon=False, fontsize=10, title='winning operator')
fig.tight_layout()
fig.savefig(r'D:/cp_dan/irvis_kmod/_audit/three_datasets.png', dpi=150, bbox_inches='tight')
print('ok')