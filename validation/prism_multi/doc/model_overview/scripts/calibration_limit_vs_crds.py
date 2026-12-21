"""The PRISM calibration-limit reference file next to the CRDS saturation file it would replace (NRS1): maps of the
SUB512 window and of the whole file, and histograms of their values. Where no clamp was measured the limit is
CRDS / factor - 2 kDN (make_calibration_limit_ref.py).
  python prism_multi/doc/model_overview/scripts/calibration_limit_vs_crds.py   (from validation/)
Output: prism_multi/doc/model_overview/calibration_limit_vs_crds.png
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

CRDS = Path(os.path.expanduser('~/crds_cache/references/jwst/nirspec/jwst_nirspec_saturation_0028.fits'))
OURS = Path('runs/prism_multi/ref/prism_nrs1_calibration_limit.fits')
OUT = Path('prism_multi/doc/model_overview/calibration_limit_vs_crds.png')
NO_SAT_CHECK = 2097152
SUB = (958, 990, 1024, 1536)                                        # SUB512 on the full detector (0-based)

with fits.open(CRDS) as h:
    r0 = int(h[0].header['SUBSTRT2']) - 1
    crds, dq = h['SCI'].data.astype(float), h['DQ'].data
with fits.open(OURS) as h:
    ours, clamp = h['SCI'].data.astype(float), h['MEASURED_CLAMP'].data.astype(float)
nocheck = (dq & NO_SAT_CHECK) != 0
rs, cs = slice(SUB[0] - r0, SUB[1] - r0), slice(SUB[2], SUB[3])
meas = np.isfinite(clamp)
print(f'file rows {r0}-{r0 + crds.shape[0] - 1}; SUB512 = file rows {rs.start}-{rs.stop - 1}')
print(f'NO_SAT_CHECK: {nocheck.sum()} pixels in the file, {nocheck[rs, cs].sum()} in SUB512 (CRDS value there: '
      f'{np.unique(crds[nocheck])[:3]})')
for name, a in (('CRDS', crds), ('ours', ours)):
    w = a[rs, cs][~nocheck[rs, cs]]
    print(f'{name}: SUB512 p1/5/50/95/99 = ' + '/'.join(f'{x:.0f}' for x in np.percentile(w, [1, 5, 50, 95, 99]))
          + f'; std {w.std():.0f}; at measured pixels median {np.median(a[meas]):.0f}')
d = (ours - crds)[rs, cs][~nocheck[rs, cs]]
print(f'ours - CRDS in SUB512: median {np.median(d):+.0f}, p5/p95 {np.percentile(d, 5):+.0f}/{np.percentile(d, 95):+.0f}'
      f'; ours lower in {np.mean(d < 0)*100:.1f} % of pixels')
print(f'measured pixels ({meas.sum()}): clamp median {np.median(clamp[meas]):.0f}; CRDS - clamp median '
      f'{np.median((crds - clamp)[meas]):+.0f}, p5/p95 {np.percentile((crds - clamp)[meas], 5):+.0f}/'
      f'{np.percentile((crds - clamp)[meas], 95):+.0f}; CRDS above clamp - 1 kDN in '
      f'{np.mean((crds - clamp)[meas] > -1e3)*100:.1f} %; ours - clamp median {np.median((ours - clamp)[meas]):+.0f}')

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig = plt.figure(figsize=(13, 11.5))
gs = fig.add_gridspec(5, 2, height_ratios=[1.25, 0.75, 0.75, 1.5, 1.5], hspace=0.55, wspace=0.12)
vmin, vmax = 54, 65
cm = plt.get_cmap('viridis').copy()
cm.set_bad('0.8')


def show(ax, a, title, extent, sub=False):
    im = ax.imshow(np.ma.masked_where(nocheck if not sub else nocheck[rs, cs], a/1e3), origin='lower', aspect='auto',
                   cmap=cm, vmin=vmin, vmax=vmax, extent=extent, interpolation='nearest')
    ax.set_title(title, loc='left', fontsize=10)
    ax.set_xlabel('detector column')
    return im


ext = (0, crds.shape[1], r0, r0 + crds.shape[0])
for j, (a, t) in enumerate(((crds, 'CRDS saturation (jwst_nirspec_saturation_0028): whole file'),
                            (ours, 'Calibration limit (ours): whole file'))):
    ax = fig.add_subplot(gs[0, j])
    im = show(ax, a, t, ext)
    ax.add_patch(plt.Rectangle((SUB[2], SUB[0]), 512, 32, fill=False, ec='w', lw=1.2))
    ax.text(SUB[2] + 256, SUB[1] + 6, 'SUB512', color='w', ha='center', fontsize=8)
    if j == 0:
        ax.set_ylabel('detector row')
    else:
        ax.set_yticklabels([])
ext = (SUB[2], SUB[3], 0, 32)
for j, (a, t) in enumerate(((crds, 'CRDS saturation: SUB512 window'), (ours, 'Calibration limit: SUB512 window'))):
    ax = fig.add_subplot(gs[1, j])
    im = show(ax, a[rs, cs], t, ext, sub=True)
    if j == 0:
        ax.set_ylabel('subarray row')
    else:
        ax.set_yticklabels([])
cax = fig.add_axes([0.915, 0.60, 0.012, 0.28])
fig.colorbar(im, cax=cax, label='threshold (kDN, raw)')
ax = fig.add_subplot(gs[2, :])
dm = np.ma.masked_where(nocheck[rs, cs], (ours - crds)[rs, cs]/1e3)
cd = plt.get_cmap('RdBu').copy()
cd.set_bad('0.8')
im2 = ax.imshow(dm, origin='lower', aspect='auto', cmap=cd, vmin=-2, vmax=2, extent=ext, interpolation='nearest')
ax.set_title('Ours minus CRDS: SUB512 window (red: our threshold is lower; grey: CRDS makes no saturation check)',
             loc='left', fontsize=10)
ax.set_xlabel('detector column')
ax.set_ylabel('subarray row')
cax2 = fig.add_axes([0.915, 0.445, 0.012, 0.085])
fig.colorbar(im2, cax=cax2, label='kDN')

ax = fig.add_subplot(gs[3, :])
bins = np.arange(50, 65.6, 0.1)
ok = ~nocheck[rs, cs]
ax.hist(crds[rs, cs][ok]/1e3, bins=bins, color='#3b6fb6', alpha=0.85, label=f'CRDS saturation ({ok.sum()} pixels)')
ax.hist(ours[rs, cs][ok]/1e3, bins=bins, color='#d1603d', alpha=0.85, label='Calibration limit (ours): clamp − 2 kDN, clamp measured or CRDS / factor')
ax.set_yscale('log')
ax.set_xlabel('threshold (kDN, raw)')
ax.set_ylabel('pixels per 100 DN')
ax.set_title('SUB512 window: every pixel with a saturation check', loc='left', fontsize=10)
ax.legend(frameon=False, loc='upper left')

ax = fig.add_subplot(gs[4, :])
bins = np.arange(56, 65.6, 0.1)
ax.hist(clamp[meas]/1e3, bins=bins, color='0.25', histtype='step', lw=1.6, label='measured clamp (level where the pixel stops rising)')
ax.hist(crds[meas]/1e3, bins=bins, color='#3b6fb6', alpha=0.85, label='CRDS saturation')
ax.hist(ours[meas]/1e3, bins=bins, color='#d1603d', alpha=0.85, label='Calibration limit (ours) = clamp − 2 kDN')
ax.set_xlabel('threshold (kDN, raw)')
ax.set_ylabel('pixels per 100 DN')
ax.set_title(f'The {meas.sum()} pixels a star has filled on the sky', loc='left', fontsize=10)
ax.legend(frameon=False, loc='upper left')
fig.savefig(OUT, dpi=140, bbox_inches='tight')
print(OUT)
