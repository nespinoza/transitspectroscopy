"""WASP-39 out of transit, held out: recorded counts per group for the core rows, data and the
forward models of pixel_subpix.py (runs with fwd), and model minus data below.
  python prism_multi/pixel_compare_plot.py <tag>[,<tag>...] [column ...]   (from validation/)
Output: prism_multi/doc/pixel/compare_<tags>_w39.png.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

TAGS = sys.argv[1].split(',')
COLS = [int(a) for a in sys.argv[2:]] or [100, 108, 116]
OUT = Path('runs/prism_multi/pixel')
ROWS = (13, 14, 15, 16, 17)
INK, COL = '#222222', ('#0072B2', '#D55E00', '#009E73')
LAB = {'subNFO': 'moving boundaries', 'flatNFO': 'pixel space',
       'subGT': 'moving boundaries', 'flatGT': 'pixel space, before',
       'flatS': 'pixel space, second spill', 'flatK': 'pixel space, second kernel',
       'flatW': 'pixel space, term from the wall', 'phys_p1': 'physical, as specified (p1)',
       'phys_p2': 'physical, voltage contrast (p2)', 'phys_p3': 'physical, hop routing (p3)'}

R = {t: np.load(OUT/(f'{t}.npz' if t.startswith('phys_') else f'subpix_{t}.npz'))
     for t in TAGS}
z = R[TAGS[0]]
rows, cols, X = z['rows'], z['cols'], z['test_recorded']
g = np.arange(1, X.shape[0] + 1)
fig, ax = plt.subplots(2*len(COLS), len(ROWS), figsize=(13, 4.6*len(COLS)), sharex=True,
                       gridspec_kw=dict(height_ratios=[2.2, 1]*len(COLS), hspace=0.32, wspace=0.42))
for m, col in enumerate(COLS):
    j = list(cols).index(col)
    for q, r in enumerate(ROWS):
        i = list(rows).index(r)
        a, b = ax[2*m, q], ax[2*m + 1, q]
        a.plot(g, X[:, i, j]/1e3, 'o', color=INK, ms=7, label='data (recorded)', zorder=3)
        b.axhline(0, color='0.6', lw=0.8)
        for t, c, ls in zip(TAGS, COL, ('-', '--', ':')):
            S = R[t]['test_model']
            a.plot(g, S[:, i, j]/1e3, ls, color=c, lw=2, label=f'{LAB.get(t, t)} ({t})')
            b.plot(g, S[:, i, j] - X[:, i, j], ls, marker='o', color=c, lw=2, ms=5)
        a.set_title(f'column {col}, row {r}', fontsize=10)
        if q == 0:
            a.set_ylabel('counts (kDN)')
            b.set_ylabel('model - data (DN)')
        if m == len(COLS) - 1:
            b.set_xlabel('group')
        b.set_xticks(g)
        for s_ in (a, b):
            s_.spines[['top', 'right']].set_visible(False)
ax[0, 0].legend(fontsize=8, frameon=False, loc='upper left')
fig.suptitle('WASP-39 out of transit, held out: recorded counts up the ramp, model and data; '
             'below, model minus data', fontsize=12, y=0.995)
out = Path('prism_multi/doc/pixel')/f'compare_{"_".join(TAGS)}_w39.png'
fig.savefig(out, dpi=110, bbox_inches='tight')
print('saved', out)
