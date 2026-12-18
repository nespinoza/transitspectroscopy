"""50 kDN fit with the retrain defaults but WASP-103 left out of training (retrain_ablation.py variant F), saved for the
transit test: adding WASP-103 raises the held-out chi2 over all pixels by 7 % (clipped: unchanged).
  PRISM_ARCHIVE=1 python prism_multi/retrain_noW103.py     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/retrain_noW103.npz  ('50000|M2 clip|train no WASP-103')
"""
import numpy as np

import direction_test as DT
import fill_onset as FO
import flow_law as FL
import joint_depletion as JD
import joint_shared_law as SL
import robust_fit as RF

FL.ARCH_EXCLUDE = ('vhs1256b_03375', 'wd1856534', 'wasp103')
FL.validity = FO.validity_filled
FL.LFILL = 50e3
vf = FL.visit_files()
train = [v for v in vf if not v.startswith(JD.HELD) and v != 'wasp19b']
T = SL.T_of(DT.NP, SL.C_CUR[:4] + FO.FLOW + FO.C_OR + FO.C_OC + DT.D_ROW + DT.D_COL)
th, *_ = RF.fit('screen', train, T, True, k=10.0, maxit=15)
np.savez('runs/prism_multi/diff/retrain_noW103.npz', **{'50000|M2 clip|train no WASP-103': th})
z = np.load('runs/prism_multi/diff/retrain_defaults.npz')['50000|M2 clip|train']
u = np.array([10, 20, 30, 40, 45, 50])*1e3/6e4
for name, t in (('with WASP-103', z), ('without', th)):
    print(name, 'curve Q/X - 1 (%) at 10-50 kDN:', np.round(100*sum(t[n]*u**(n + 1) for n in range(6)), 3))
