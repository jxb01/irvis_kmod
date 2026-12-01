import os
os.makedirs("D:/cp_dan/irvis_kmod/logs", exist_ok=True)
import realdata, numpy as np
print("prepare:")
realdata.prepare()
print("build small batch:")
d = realdata.build_data(4, 128, 128, False, 424242)
print({k: (v.shape, v.dtype, float(v.min()), float(v.max())) for k, v in d.items()})
print("val split:")
e = realdata.build_data(4, 128, 128, True, 999000)
print({k: (v.shape, float(v.min()), float(v.max())) for k, v in e.items()})
import metrics as M
fm = M.FusionMetrics(e["ir"][0], e["vs"][0])
print("metrics on one real pair, F=IR:", {k: round(v, 3) for k, v in fm(e["ir"][0]).items()})