import os, sys
import numpy as np
sys.path.insert(0, r'D:/cp_dan/irvis_kmod')
sys.path.insert(0, r'D:/cp_dan/irvis_kmod/_audit')
os.chdir(r'D:/cp_dan/irvis_kmod')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import realdata
from scipy.ndimage import uniform_filter
from audit_baselines import op_wta_var, op_lp_maxabs, hp

ev = realdata.build_data(96, 256, 320, False, 999123)
i = 37
a, b = ev['ir'][i], ev['vs'][i]
mx, mn, md = np.maximum(a, b), np.minimum(a, b), 0.5 * (a + b)
lp = op_lp_maxabs(a, b)
panels = [('visible', b), ('infrared', a), ('max(IR,VIS)', mx),
          ('min(IR,VIS)', mn), ('mean', md), ('Laplacian max-abs', lp)]
fig, ax = plt.subplots(2, 3, figsize=(13.5, 7.2))
for k, (name, im) in enumerate(panels):
    r, c = divmod(k, 3)
    ax[r, c].imshow(im, cmap='gray', vmin=0, vmax=1)
    ax[r, c].set_title(name, fontsize=12)
    ax[r, c].axis('off')
fig.suptitle('Trivial pixel-wise rules on one FLIR-aligned pair (256x320)', fontsize=13)
fig.tight_layout()
out = r'D:/cp_dan/irvis_kmod/_audit/ops_panel.png'
fig.savefig(out, dpi=130, bbox_inches='tight')
print('saved', out)