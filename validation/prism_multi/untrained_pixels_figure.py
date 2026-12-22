"""Figure of untrained_pixels.py: the average pixel term against level, and what the unknown terms do to WASP-39 b's depths"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tests'))
import _support  # noqa: E402,F401
from transitspectroscopy.core.charge_response import ChargeResponse  # noqa: E402

D = 'runs/prism_multi/untrained/'
m = ChargeResponse.load('runs/prism_multi/ref/prism_nrs1_sub512_charge_response.fits')
K, a, cap = np.array(m.pixel_knots), m.pixel_coeffs, np.where(np.isfinite(m.pixel_cap), m.pixel_cap, 0)
X = np.linspace(0, 52e3, 200)
f = lambda i, x: 100*sum(a[i[0], i[1], j]*np.maximum(x - k, 0)/1e4 for j, k in enumerate(K))
pix = np.array(np.where((a != 0).any(-1) & (cap > 20e3))).T
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for i in pix:
    x = X[X <= cap[tuple(i)]]
    ax[0].plot(x/1e3, f(i, x), c='0.75', lw=.5, zorder=1)
q, n = [], []
for x in X:
    v = np.array([f(i, x) for i in pix if cap[tuple(i)] >= x])
    q.append([v.mean(), v.std()/max(len(v), 1)**.5] if len(v) > 20 else [np.nan]*2)
q = np.array(q)
ax[0].fill_between(X/1e3, q[:, 0] - q[:, 1], q[:, 0] + q[:, 1], color='C0', alpha=.4, zorder=2)
ax[0].plot(X/1e3, q[:, 0], c='C0', lw=2, zorder=3)
ax[0].axhline(0, c='k', lw=.7)
ax[0].set(xlabel='level (kDN)', ylabel="pixel's own term (% of the charge)", ylim=(-3, 3),
          title='One line per trained pixel; blue: average and its error')
z = np.load(D + 'depth_errors.npz')
wl = z['wl']
g = np.isfinite(wl)
sd = z['held'].std(0)
ax[1].plot(wl[g], sd[g], '.', c='C1', ms=5)
ax[1].set(xlabel='wavelength (um)', ylabel='depth uncertainty, one column (ppm)', xlim=(.55, 5.3), ylim=(-5, 300),
          title='WASP-39 b: from pixels brighter than in the training')
fig.tight_layout()
fig.savefig(D + 'untrained_pixels.png', dpi=130)
