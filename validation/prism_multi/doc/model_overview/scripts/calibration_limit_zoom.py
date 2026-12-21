"""The PRISM calibration-limit reference file in the SUB512 window, colour scale zoomed on the values of most pixels
(59-62 kDN), with the measured pixels marked and their values along the dispersion direction.
  python prism_multi/doc/model_overview/scripts/calibration_limit_zoom.py   (from validation/)
Output: prism_multi/doc/model_overview/calibration_limit_zoom.png
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

OURS = Path('runs/prism_multi/ref/prism_nrs1_calibration_limit.fits')
OUT = Path('prism_multi/doc/model_overview/calibration_limit_zoom.png')
SUB = (958, 990, 1024, 1536)
VMIN, VMAX = 59, 62

with fits.open(OURS) as h:
    h.info()
    r0 = int(h[0].header['SUBSTRT2']) - 1
    ours, clamp = h['SCI'].data.astype(float), h['MEASURED_CLAMP'].data.astype(float)
rs, cs = slice(SUB[0] - r0, SUB[1] - r0), slice(SUB[2], SUB[3])
L, C = ours[rs, cs]/1e3, clamp[rs, cs]/1e3
meas = np.isfinite(C)
rr, cc = np.where(meas)
v = L[meas]
print(f'measured pixels: {meas.sum()}; rows {np.bincount(rr, minlength=32).nonzero()[0]}; columns {cc.min()}-{cc.max()}')
print('per row:', {int(r): int(n) for r, n in zip(*np.unique(rr, return_counts=True))})
print('limit at measured pixels p1/5/16/50/84/95/99: ' + '/'.join(f'{x:.2f}' for x in np.percentile(v, [1, 5, 16, 50, 84, 95, 99])),
      f'; std {v.std():.2f}; min {v.min():.2f} max {v.max():.2f}')
print(f'inside {VMIN}-{VMAX}: {np.mean((v >= VMIN) & (v <= VMAX))*100:.1f} %; below {VMIN}: {(v < VMIN).sum()}; above {VMAX}: {(v > VMAX).sum()}')
print(f'unmeasured value: {np.unique(L[~meas])}')
# pixel-to-pixel: difference between measured neighbours along a row
d = []
for r in np.unique(rr):
    c = np.sort(cc[rr == r])
    a = L[r, c]
    d.append((a[1:] - a[:-1])[np.diff(c) == 1])
d = np.concatenate(d)
print(f'adjacent measured pixels along a row: {d.size} pairs, robust scatter of the difference {1.4826*np.median(np.abs(d - np.median(d))):.2f} kDN')

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(4, 1, figsize=(13, 11), gridspec_kw=dict(height_ratios=[1, 1, 1.3, 1.2], hspace=0.62))
ext = (SUB[2], SUB[3], 0, 32)
im = axs[0].imshow(L, origin='lower', aspect='auto', cmap='viridis', vmin=VMIN, vmax=VMAX, extent=ext, interpolation='nearest')
axs[0].set_title(f'Calibration limit (ours), SUB512 window, colour scale {VMIN}-{VMAX} kDN', loc='left', fontsize=10)
c0, c1 = cc.min() - 6, cc.max() + 7
r_lo, r_hi = rr.min() - 2, rr.max() + 3
axs[0].add_patch(plt.Rectangle((SUB[2] + c0, r_lo), c1 - c0, r_hi - r_lo, fill=False, ec='w', lw=1, ls='--'))
im = axs[1].imshow(L[r_lo:r_hi, c0:c1], origin='lower', aspect='auto', cmap='viridis', vmin=VMIN, vmax=VMAX,
                   extent=(SUB[2] + c0, SUB[2] + c1, r_lo, r_hi), interpolation='nearest')
axs[1].set_title('Zoom on the dashed box: the pixels a star has filled (limit = measured clamp − 2 kDN); '
                 'around them, unmeasured pixels (CRDS / factor − 2 kDN)', loc='left', fontsize=10)
for ax in axs[:2]:
    ax.set_xlabel('detector column')
    ax.set_ylabel('subarray row')
    fig.colorbar(im, ax=ax, pad=0.01, label='limit (kDN, raw)', extend='both')
ax = axs[2]
rows = np.unique(rr)
cols = plt.get_cmap('tab10')
for i, r in enumerate(rows):
    s = rr == r
    ax.plot(SUB[2] + cc[s], L[r, cc[s]], 'o', ms=3.5, color=cols(i % 10), label=f'row {r} ({s.sum()})')
ax.axhline(np.unique(L[~meas])[0], color='0.4', lw=0.8, ls=':')
ax.text(SUB[2] + c1 - 1, np.unique(L[~meas])[0] + 0.05, 'unmeasured pixels', ha='right', fontsize=8, color='0.3')
ax.axhspan(VMIN, VMAX, color='0.93', zorder=0)
ax.set_xlim(SUB[2] + c0, SUB[2] + c1)
ax.set_xlabel('detector column')
ax.set_ylabel('limit (kDN, raw)')
ax.set_title('Limit of each measured pixel along the dispersion direction, by row (grey band: the colour range above)', loc='left', fontsize=10)
ax.legend(frameon=False, ncol=len(rows), fontsize=8, loc='lower center', bbox_to_anchor=(0.5, -0.42))
ax = axs[3]
ax.hist(v, bins=np.arange(np.floor(v.min()*10)/10, v.max() + 0.1, 0.1), color='#d1603d')
ax.axvspan(VMIN, VMAX, color='0.93', zorder=0)
ax.axvline(np.median(v), color='k', lw=0.8)
ax.set_xlabel('limit (kDN, raw)')
ax.set_ylabel('pixels per 100 DN')
ax.set_title(f'The {meas.sum()} measured pixels: median {np.median(v):.2f} kDN, 16-84 % {np.percentile(v, 16):.2f}-{np.percentile(v, 84):.2f} kDN', loc='left', fontsize=10)
fig.savefig(OUT, dpi=140, bbox_inches='tight')
print(OUT)
