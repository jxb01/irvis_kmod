import sys, time, os
sys.path.insert(0, r'D:/cp_dan/irvis_kmod')
os.chdir(r'D:/cp_dan/irvis_kmod')
import numpy as np, torch, scipy
print('py', sys.version.split()[0], 'torch', torch.__version__, 'numpy', np.__version__, 'scipy', scipy.__version__)
print('cuda', torch.cuda.is_available())
import realdata, metrics as M
ev = realdata.build_data(2, 256, 320, False, 999123)
a, b = ev['ir'][0], ev['vs'][0]
print('shapes', a.shape, float(a.min()), float(a.max()), float(a.mean()))
t0 = time.time(); fm = M.FusionMetrics(a, b); t1 = time.time()
print('FusionMetrics init %.2fs' % (t1 - t0))
t0 = time.time(); v = fm(np.maximum(a, b)); t1 = time.time()
print('one call %.2fs' % (t1 - t0), {k: round(x, 3) for k, x in v.items()})