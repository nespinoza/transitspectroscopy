"""Where the sky falls in SUB512: the blank-sky PRISM exposures of CAL 4464 and 6635 cut to the
subarray of the time series. The visit of 2024-03-27 (4464 LAT90) has a source in the slit: saved, left out
of the means.  python prism_multi/background_look.py  ->  runs/prism_multi/background/"""
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

OUT = 'runs/prism_multi/background'
os.makedirs(OUT, exist_ok=True)
with fits.open('runs/wasp39/prism_chresp/rate_chresp.fits', memmap=True) as h:
    p = h[0].header
    c0, r0, nc, nr = p['SUBSTRT1'], p['SUBSTRT2'], p['SUBSIZE1'], p['SUBSIZE2']
    star = np.nanmedian(h['SCI'].data[:200], 0)
z = np.load(sorted(glob.glob('runs/wasp39/prism_chresp/spec_chresp_box_seg002*.npz'))[0])
x, wave, trace = z['x'].astype(int), z['wavelengths'], z['trace']
print('SUB512 starts', c0, r0, 'size', nc, nr, '| trace row', trace.min(), trace.max())
sky, names = [], []
for f in sorted(glob.glob('data/bots_background/*nrs1_rate.fits')):
    with fits.open(f) as h:
        p = h[0].header
        i, j = r0 - p['SUBSTRT2'], c0 - p['SUBSTRT1']
        full = np.where(h['DQ'].data & 1, np.nan, h['SCI'].data)
        sky.append(full[i:i+nr, j:j+nc])
        names.append(f"{p['PROGRAM']} {p['TARGPROP']} {p['DATE-OBS']}")
        print(names[-1], 'starts', p['SUBSTRT1'], p['SUBSTRT2'], 'cut', sky[-1].shape)
sky = np.array(sky)
blank = np.array(['2024-03-27' not in n for n in names])
np.savez(f'{OUT}/sky_sub512.npz', sky=sky, names=names, x=x, wave=wave, trace=trace, star=star)
rows = np.arange(nr)
bands = ((.7, 1), (1, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 4.5), (4.5, 5.2))
print('\nmedian over columns, DN/s, by row; mean of the visits without a source')
print('row  ' + ' '.join('%4.1f-%3.1f' % b for b in bands) + '   dark columns')
m = np.nanmean(sky[blank], 0)
unlit = np.setdiff1d(np.arange(5, nc-5), np.arange(x.min()-15, x.max()+15))
for r in rows:
    print('%3d  ' % r + ' '.join('%8.3f' % np.nanmedian(m[r, x[(wave > a) & (wave < b)]]) for a, b in bands)
          + '   %8.3f' % np.nanmedian(m[r, unlit]))
fig, ax = plt.subplots(3, 1, figsize=(11, 11), gridspec_kw=dict(height_ratios=(1, 1, 2)))
ax[0].imshow(star, origin='lower', aspect='auto', vmin=0, vmax=20, cmap='viridis')
ax[0].set_title('WASP-39 b, median rate, 0 to 20 DN/s')
im = ax[1].imshow(np.nanmean(sky[blank], 0), origin='lower', aspect='auto', vmin=-.3, vmax=2, cmap='viridis')
ax[1].set_title('blank sky, mean of the three visits without a source, -0.3 to 2 DN/s')
for a in ax[:2]:
    a.plot(x, trace, 'w--', lw=.7); a.set_ylabel('row')
for s, n in zip(sky[blank], np.array(names)[blank]):
    ax[2].plot(rows, np.nanmedian(s[:, x[(wave > 1) & (wave < 4.5)]], 1), 'o-', ms=4, label=n)
t = np.median(trace)
ax[2].axvspan(-.5, t-8, color='.88'); ax[2].axvspan(t+8, nr-.5, color='.88', label='1/f pixels (8 or more rows from the trace)')
ax[2].axvline(t, color='k', ls='--', lw=.7); ax[2].axhline(0, color='k', lw=.5)
ax[2].set_xlabel('row of SUB512'); ax[2].set_ylabel('DN/s per pixel, median 1 to 4.5 um'); ax[2].legend()
fig.tight_layout(); fig.savefig(f'{OUT}/sky_sub512.png', dpi=110)
