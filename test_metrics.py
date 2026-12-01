"""Degenerate checks for the fusion metrics.

The fused-image metrics do NOT peak at F == A.  Their peak is a perfect fusion,
which contains what each source has and lacks.  So the meaningful self-checks are
per source:

    MI(A,A)                = H(A)           (entropy of A)
    nmi_blocks(A,A)        = 1
    qabf(A,A,A)            = 1
    qp(A,A,A)              = 1
    qy(A,A,A)              = 1
    vif_single(A,A)        = 1              (so VIF(A,A) = 1)
"""
import numpy as np
from data import build_data
import metrics as M

d = build_data(3, 48, 48, False, 5)
ok = True
for i in range(3):
    a = M._clip01(d["ir"][i])
    b = M._clip01(d["vs"][i])
    ha = M.entropy(a)
    m_aa = M.mi(a, a)
    n_aa = M.nmi_blocks(a, a)
    q_aa = M.qabf(a, a, a)
    p_aa = M.qp(a, a, a)
    y_aa = M.qy(a, a, a)
    v_aa = M.vif_single(a, a)[0]
    v_ab = M.vif_single(a, b)[0]
    print("img %d  H(A)=%.3f  MI(A,A)=%.3f  NCIE=%.3f  Qabf=%.3f  Qp=%.3f  Qy=%.3f  VIF(A,A)=%.3f  VIF(A,B)=%.3f"
          % (i, ha, m_aa, n_aa, q_aa, p_aa, y_aa, v_aa, v_ab))
    ok &= abs(m_aa - ha) < 1e-6
    ok &= abs(n_aa - 1.0) < 1e-6
    ok &= q_aa > 0.99
    ok &= p_aa > 0.99
    ok &= y_aa > 0.99
    ok &= abs(v_aa - 1.0) < 1e-3

print("")
print("all per-source degeneracy checks pass:", bool(ok))
print("VIF scales used at 48x48:", M.vif_single(d["ir"][0], d["vs"][0])[1])

print("")
print("does a perfect fusion beat a single source?  (sanity of direction)")
a = M._clip01(d["ir"][0])
b = M._clip01(d["vs"][0])
fm = M.FusionMetrics(a, b)
for name, f in [("F=IR", a), ("F=VIS", b), ("F=max(IR,VIS)", np.maximum(a, b))]:
    m = fm(f)
    print("  %-16s MI=%.2f NCIE=%.3f Qabf=%.3f Qp=%.3f Qy=%.3f VIF=%.3f"
          % (name, m["MI"], m["NCIE"], m["Qabf"], m["Qp"], m["Qy"], m["VIF"]))