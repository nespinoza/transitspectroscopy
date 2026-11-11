"""WASP-39 out of transit, held out: counts per group for the core rows, the moving-boundary model
(pixel_subpix.py) against the static-map model (pixel_wall.py), and model minus data.
  python prism_multi/pixel_subpix_plot.py <subpix tag> <wall tag> [column ...]   (from validation/)
Output: prism_multi/doc/pixel/subpix_<tag>_w39.png and the numbers on screen.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

TAG, WALL = sys.argv[1], sys.argv[2]
COLS = [int(a) for a in sys.argv[3:]] or [100, 108, 116]
OUT = Path('runs/prism_multi/pixel')
SC, U0 = 6e4, 2e4/6e4
ROWS = (13, 14, 15, 16, 17)
NEW, OLD, INK = '#0072B2', '#D55E00', '#222222'

n = np.load(OUT/f'subpix_{TAG}.npz')
o = np.load(OUT/f'{WALL}.npz')
txt = open(OUT/f'{WALL}.log').read()
ELOW = np.array(txt[txt.index('three terms [') + 13:].split(']')[0].split(), float)


def old_linear(X, c):
    """The curve of pixel_wall.py: lamp terms below 20 kDN and its three fitted terms above."""
    u = X/SC
    v = np.maximum(u - U0, 0.)/(1 - U0)
    T = (np.ones_like(v), 2*v - 1, 2*(2*v - 1)**2 - 1)
    return X + X*sum(ELOW[k]*u**(k + 1) for k in range(3)) + X*v**2*sum(c[k]*T[k] for k in range(3))


rows, cols = n['rows'], n['cols']
X = n['test_recorded']
Dn, Sn = n['test_linear'], n['test_model']
jo = np.searchsorted(o['cols'], cols)
Do, So = old_linear(X, o['c']), o['S'][:, :, jo]
g = np.arange(1, X.shape[0] + 1)
print('median |model - data| in DN over columns 90-125, by row and group (new | old):')
for r in ROWS:
    i = list(rows).index(r)
    a, b = np.median(np.abs(Sn - Dn)[:, i], axis=1), np.median(np.abs(So - Do)[:, i], axis=1)
    print(f'  row {r}: ' + ' '.join(f'{v:5.0f}' for v in a) + '  | '
          + ' '.join(f'{v:5.0f}' for v in b))
fig, ax = plt.subplots(2*len(COLS), len(ROWS), figsize=(13, 4.6*len(COLS)), sharex=True,
                       gridspec_kw=dict(height_ratios=[2.2, 1]*len(COLS), hspace=0.32, wspace=0.42))
for m, col in enumerate(COLS):
    j = list(cols).index(col)
    for q, r in enumerate(ROWS):
        i = list(rows).index(r)
        a, b = ax[2*m, q], ax[2*m + 1, q]
        a.plot(g, Dn[:, i, j]/1e3, 'o', color=INK, ms=7, label='data (lamp curve)', zorder=3)
        a.plot(g, Sn[:, i, j]/1e3, '-', color=NEW, lw=2, label='moving boundaries (new)')
        a.plot(g, So[:, i, j]/1e3, '--', color=OLD, lw=2, label='static map (wall_all12)')
        a.set_title(f'column {col}, row {r}', fontsize=10)
        b.axhline(0, color='0.6', lw=0.8)
        b.plot(g, Sn[:, i, j] - Dn[:, i, j], '-o', color=NEW, lw=2, ms=5)
        b.plot(g, So[:, i, j] - Do[:, i, j], '--s', color=OLD, lw=2, ms=5)
        if q == 0:
            a.set_ylabel('counts (kDN)')
            b.set_ylabel('model - data (DN)')
        if m == len(COLS) - 1:
            b.set_xlabel('group')
        b.set_xticks(g)
        for s_ in (a, b):
            s_.spines[['top', 'right']].set_visible(False)
ax[0, 0].legend(fontsize=8, frameon=False, loc='upper left')
fig.suptitle('WASP-39 out of transit, held out: counts up the ramp, model and data; below, their '
             'difference', fontsize=12, y=0.995)
out = Path('prism_multi/doc/pixel')/f'subpix_{TAG}_w39.png'
fig.savefig(out, dpi=110, bbox_inches='tight')
print('saved', out)
