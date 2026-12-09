"""How uniform are the FLAT5 lamp images (SUB512 PRISM, 110 groups)?

Rate = counts gained over groups 2-10 (below ~10 kDN), dark rows 0-4 removed per column (as
lamp_G_fit.py). Top: rate per epoch. Middle: rate divided by its column's median over rows 9-20, which
takes out the lamp's spectrum along the columns and leaves the uniformity along the column (the
direction the stars' charge moves between rows). Bottom: profiles along the rows at the columns of the
stars' patch, and the epoch-to-epoch ratio.
  python prism_multi/lamp_uniformity_plot.py   (from validation/)
Output: prism_multi/doc/pixel/lamp_uniformity.png, runs/prism_multi/pixel/lamp_uniformity.txt
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

np.seterr(divide='ignore', invalid='ignore')
lm = np.load('runs/prism_multi/brainstorm/lamp_meds.npz')
EP = ('2024', '2025', '2026')
ROWS = np.arange(9, 21)
rate = {}
for e in EP:
    d = lm[e].astype(float)
    d = d - np.median(d[:, 0:5], axis=1, keepdims=True)
    rate[e] = (d[9] - d[1])/8.                  # DN per group, groups 2-10
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig = plt.figure(figsize=(13, 11))
gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1.1, 1.1], hspace=0.55, wspace=0.25)
vmax = np.percentile(rate['2025'][ROWS], 99.5)
lines = ['FLAT5 lamp uniformity; rate over groups 2-10 (DN/group); normalised = rate / median of its column over rows 9-20']
for i, e in enumerate(EP):
    a = fig.add_subplot(gs[0, i])
    im = a.imshow(rate[e], origin='lower', aspect='auto', cmap='viridis', vmin=0, vmax=vmax,
                  interpolation='nearest')
    a.set_title(f'{e}: rate (DN/group)', loc='left')
    a.set_xlabel('column'); a.set_ylabel('row')
    a.add_patch(plt.Rectangle((89.5, 10.5), 36, 9, fill=False, ec='w', lw=1, ls='--'))
    fig.colorbar(im, ax=a, fraction=0.04)
    nrm = rate[e]/np.median(rate[e][ROWS], 0, keepdims=True)
    a = fig.add_subplot(gs[1, i])
    im = a.imshow(nrm, origin='lower', aspect='auto', cmap='RdBu_r', norm=TwoSlopeNorm(1, 0.9, 1.1),
                  interpolation='nearest')
    a.set_title(f'{e}: rate / column median (rows 9-20)', loc='left')
    a.set_xlabel('column'); a.set_ylabel('row')
    a.set_ylim(6.5, 23.5)
    a.add_patch(plt.Rectangle((89.5, 10.5), 36, 9, fill=False, ec='k', lw=1, ls='--'))
    fig.colorbar(im, ax=a, fraction=0.04)
    for lab, cs in (('all lit columns 16-335', np.arange(16, 336)), ('stars\' patch, columns 90-125', np.arange(90, 126))):
        v = nrm[np.ix_(np.arange(11, 20), cs)]
        prof = np.median(v, 1)
        lines.append(f'{e}, {lab}, rows 11-19: pixel scatter {100*1.4826*np.median(np.abs(v - np.median(v))):.2f}%; '
                     'row profile (% from 1) ' + ' '.join(f'{100*(p - 1):+.2f}' for p in prof))
a = fig.add_subplot(gs[2, :2])
cs = np.arange(90, 126)
for e, c, ls in zip(EP, ('#0072B2', '#D55E00', '#009E73'), ('-', '--', '-.')):
    nrm = rate[e]/np.median(rate[e][ROWS], 0, keepdims=True)
    a.plot(np.arange(32), np.median(nrm[:, cs], 1), ls, color=c, marker='o', ms=4, label=f'{e}, median of columns 90-125')
    a.fill_between(np.arange(32), *np.percentile(nrm[:, cs], [16, 84], axis=1), color=c, alpha=0.12, lw=0)
a.axvspan(10.5, 19.5, color='0.85', alpha=0.5, lw=0)
a.text(15, 1.12, 'rows of the stars\' trace (11-19)', ha='center', fontsize=8, color='0.35')
a.set_ylim(0.3, 1.15); a.set_xlabel('row'); a.set_ylabel('rate / column median')
a.set_title('Along the column, at the stars\' columns (band: 16-84% of the 36 columns)', loc='left')
a.legend(frameon=False, fontsize=8, loc='lower right')
a = fig.add_subplot(gs[2, 2])
for e, c in zip(EP, ('#0072B2', '#D55E00', '#009E73')):
    nrm = rate[e]/np.median(rate[e][ROWS], 0, keepdims=True)
    v = nrm[11:20, 16:336].ravel()
    a.hist(100*(v - 1), bins=np.linspace(-6, 6, 61), histtype='step', color=c, lw=1.5, label=e)
a.set_xlabel('pixel, rows 11-19: % from column median'); a.set_ylabel('pixels')
a.set_title('Pixel-to-pixel spread', loc='left'); a.legend(frameon=False, fontsize=8)
a = fig.add_subplot(gs[3, :])
with np.errstate(divide='ignore', invalid='ignore'):
    rt = rate['2026']/rate['2024']
    rt = rt/np.median(rt[ROWS], 0, keepdims=True)           # each column: the lamp's spectrum changes between epochs
im = a.imshow(rt, origin='lower', aspect='auto', cmap='RdBu_r', norm=TwoSlopeNorm(1, 0.97, 1.03), interpolation='nearest')
a.set_ylim(6.5, 23.5); a.set_xlabel('column'); a.set_ylabel('row')
a.set_title('Repeatability: rate 2026 / rate 2024, each column divided by its median over rows 9-20', loc='left')
fig.colorbar(im, ax=a, fraction=0.02)
v = rt[11:20, 16:336]
lines.append(f'2026/2024 per column, rows 11-19, columns 90-125: scatter {100*1.4826*np.median(np.abs(rt[11:20, 90:126] - 1)):.2f}%')
lines.append(f'2026/2024, rows 11-19, columns 16-335: scatter {100*1.4826*np.median(np.abs(v - np.median(v))):.2f}%')
fig.suptitle('NIRSpec PRISM SUB512 lamp flats (FLAT5): how uniform is the illumination?', x=0.01, ha='left', fontsize=11)
o = Path('prism_multi/doc/pixel/lamp_uniformity.png')
fig.savefig(o, dpi=110, bbox_inches='tight')
Path('runs/prism_multi/pixel/lamp_uniformity.txt').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines)); print('saved', o)
