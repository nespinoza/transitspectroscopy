"""PRISM light curves from our estimator with the CRDS 0024 mean curve in place of the lamp curve, without
the slope factor (the factor per bin is kept, to apply it after the fit). Same blocks, bins and
errors as lc_prism.npz. Run from validation/. Output: runs/wasp39/juliet/lc_crds.npz.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_colsum_lc as C  # noqa: E402
import wasp39_juliet as W  # noqa: E402

OUT = Path('runs/wasp39/juliet')
r = C.run('wasp39', None, directory='runs/prism_multi/means', quiet=True, curve='0024')
t = r['times'] + (2400000.5 if r['times'][0] < 2.4e6 else 0.)
wl, flux, w, ms = r['wl'], r['flux'].astype(float), r['w'], r['mean_sum']
var = np.full(flux.shape[1], np.nan)
for j in range(flux.shape[1]):
    u = np.nonzero(w[:, j])[0]
    if not len(u):
        continue
    c = np.maximum(ms[u, j], 1.)
    cov = np.minimum.outer(c, c)/C.GAIN + 11*27.9**2
    cov[np.diag_indices(len(u))] += 11*C.READ_NOISE**2
    var[j] = w[u, j] @ cov @ w[u, j]/int(r['block'])
good = np.isfinite(wl) & np.isfinite(var) & np.all(np.isfinite(flux), axis=0)
ref = np.load(OUT/'lc_prism.npz')
F, E, cen, kap = [], [], [], []
for lo, hi in zip(ref['lo'], ref['hi']):
    m = good & (wl >= lo) & (wl < hi)
    if not m.any():
        continue
    f = flux[:, m].sum(1)
    y = W.normalise(t, f, W.T0S['prism'])
    F.append(y)
    E.append(np.sqrt(var[m].sum())/(np.median(f)/np.median(y)))
    cen.append(0.5*(lo + hi))
    kap.append(r['resp_a'][m].sum()/r['resp_b'][m].sum())
m = good & (wl > 0.6) & (wl < 5.3)
np.savez(OUT/'lc_crds.npz', t=t, flux=np.array(F), err=np.array(E), centres=cen, kappa_fit=kap, kappa=np.ones(len(cen)),
         white=W.normalise(t, flux[:, m].sum(1), W.T0S['prism']), white_err=np.sqrt(var[m].sum())/np.median(flux[:, m].sum(1)),
         lo=np.array(cen) - 0.02, hi=np.array(cen) + 0.02)
print(f'{len(t)} blocks, {len(cen)} bins; factor in 2.8-4 um {np.median(np.array(kap)[(np.array(cen) > 2.8) & (np.array(cen) < 4)]):.4f}')
