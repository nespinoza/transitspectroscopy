"""CRDS saturation values at the pixels whose clamp (level where the recorded signal stops rising) was measured on the
sky, against those clamps and against our calibration limit.
  python prism_multi/doc/model_overview/scripts/crds_at_measured_pixels.py   (from validation/)
Output: prism_multi/doc/model_overview/crds_at_measured_pixels.png
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from scipy.stats import spearmanr

CRDS = Path(os.path.expanduser('~/crds_cache/references/jwst/nirspec/jwst_nirspec_saturation_0028.fits'))
OURS = Path('runs/prism_multi/ref/prism_nrs1_calibration_limit.fits')
OUT = Path('prism_multi/doc/model_overview/crds_at_measured_pixels.png')
SUB = (958, 990, 1024, 1536)
NO_SAT_CHECK = 2097152

with fits.open(CRDS) as h:
    r0 = int(h[0].header['SUBSTRT2']) - 1
    crds, dq = h['SCI'].data.astype(float)/1e3, h['DQ'].data
with fits.open(OURS) as h:
    ours, clamp = h['SCI'].data.astype(float)/1e3, h['MEASURED_CLAMP'].data.astype(float)/1e3
meas = np.isfinite(clamp)
print('measured pixels with NO_SAT_CHECK in CRDS:', ((dq & NO_SAT_CHECK) != 0)[meas].sum())
c, k, o = crds[meas], clamp[meas], ours[meas]
rs, cs = slice(SUB[0] - r0, SUB[1] - r0), slice(SUB[2], SUB[3])
rest = crds[rs, cs][~meas[rs, cs] & ((dq[rs, cs] & NO_SAT_CHECK) == 0)]
pc = lambda a: '/'.join(f'{x:.2f}' for x in np.percentile(a, [1, 5, 16, 50, 84, 95, 99]))
mad = lambda a: 1.4826*np.median(np.abs(a - np.median(a)))
print(f'CRDS at measured pixels   p1/5/16/50/84/95/99: {pc(c)}; std {c.std():.2f}, MAD {mad(c):.2f}; min {c.min():.2f} max {c.max():.2f}')
print(f'CRDS, rest of SUB512      p1/5/16/50/84/95/99: {pc(rest)}; std {rest.std():.2f}, MAD {mad(rest):.2f}')
print(f'clamp                     p1/5/16/50/84/95/99: {pc(k)}; std {k.std():.2f}, MAD {mad(k):.2f}')
d = c - k
print(f'CRDS - clamp              p1/5/16/50/84/95/99: {pc(d)}; std {d.std():.2f}, MAD {mad(d):.2f}')
print(f'CRDS above clamp: {(d > 0).sum()}; within 1 kDN below: {np.mean(d > -1)*100:.1f} %; within 2 kDN below (above our limit): '
      f'{np.mean(c > o)*100:.1f} %; more than 4 kDN below: {np.mean(d < -4)*100:.1f} %')
print(f'rank correlation CRDS vs clamp: {spearmanr(c, k)[0]:.2f}; Pearson {np.corrcoef(c, k)[0, 1]:.2f}')
rr, cc = np.where(meas)
for r in np.unique(rr):
    s = rr == r
    print(f'  subarray row {r + r0 - SUB[0]}: n {s.sum()}, CRDS median {np.median(c[s]):.2f}, clamp median {np.median(k[s]):.2f}, CRDS - clamp {np.median(d[s]):+.2f}')

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 3, figsize=(14, 4.3), gridspec_kw=dict(wspace=0.25))
ax = axs[0]
bins = np.arange(54, 65.1, 0.2)
ax.hist(c, bins=bins, color='#3b6fb6', alpha=0.85, label=f'CRDS saturation (median {np.median(c):.1f})')
ax.hist(k, bins=bins, color='0.2', histtype='step', lw=1.6, label=f'measured clamp (median {np.median(k):.1f})')
ax.hist(o, bins=bins, color='#d1603d', histtype='step', lw=1.6, label=f'our limit = clamp − 2 (median {np.median(o):.1f})')
ax.set_xlabel('threshold (kDN, raw)'); ax.set_ylabel('pixels per 200 DN')
ax.set_title(f'The {meas.sum()} measured pixels', loc='left', fontsize=10)
ax.legend(frameon=False, fontsize=8, loc='upper left')
ax = axs[1]
ax.plot(k, c, 'o', ms=3.5, color='#3b6fb6', alpha=0.8)
lim = [min(c.min(), k.min()) - 0.3, max(c.max(), k.max()) + 0.3]
ax.plot(lim, lim, color='0.2', lw=0.9); ax.text(lim[1] - 0.1, lim[1] - 0.35, 'CRDS = clamp', ha='right', fontsize=8, rotation=0)
ax.plot(lim, np.array(lim) - 2, color='#d1603d', lw=0.9, ls='--'); ax.text(lim[1] - 0.1, lim[1] - 2.45, 'our limit', ha='right', fontsize=8, color='#d1603d')
ax.set_xlim(k.min() - 0.3, k.max() + 0.3); ax.set_ylim(lim)
ax.set_xlabel('measured clamp (kDN, raw)'); ax.set_ylabel('CRDS saturation (kDN, raw)')
ax.set_title(f'Pixel by pixel (rank correlation {spearmanr(c, k)[0]:.2f})', loc='left', fontsize=10)
ax = axs[2]
ax.hist(d, bins=np.arange(np.floor(d.min()), 1.01, 0.2), color='#3b6fb6', alpha=0.85)
ax.axvline(0, color='0.2', lw=0.9); ax.axvline(-2, color='#d1603d', lw=0.9, ls='--')
ax.text(-2.15, ax.get_ylim()[1]*0.95, 'our limit', color='#d1603d', fontsize=8, va='top', ha='right')
ax.text(0.05, ax.get_ylim()[1]*0.95, 'clamp', fontsize=8, va='top')
ax.set_xlabel('CRDS saturation − measured clamp (kDN)'); ax.set_ylabel('pixels per 200 DN')
ax.set_title(f'Distance of CRDS below the clamp (median {np.median(d):+.1f} kDN)', loc='left', fontsize=10)
fig.savefig(OUT, dpi=140, bbox_inches='tight')
print(OUT)
