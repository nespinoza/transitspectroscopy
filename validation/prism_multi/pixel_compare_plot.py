"""Held-out visit (WASP-39 out of transit unless the run says otherwise): recorded counts per group for the core rows, data and the
forward models of pixel_subpix.py (runs with fwd), and model minus data below.
  python prism_multi/pixel_compare_plot.py <tag>[,<tag>...] [column ...]   (from validation/)
Output: prism_multi/doc/pixel/compare_<tags>_<visit>.png (w39 for WASP-39).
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
       'flatW': 'pixel space, term from the wall', 't1flatW': 'earlier model, moving boundaries (flatW)', 'phys_p1': 'physical, as specified (p1)',
       'phys_p2': 'physical, voltage contrast (p2)', 'phys_p3': 'physical, hop routing (p3)',
       'phys_t1new': 'physical, hop routing (p3)', 'phys_k1': 'physical, depletion contrast (k1)',
       'phys_t1k1': 'physical, depletion contrast (k1)', 'phys_f1': 'physical, family offsets (f1)',
       'phys_S2': 'physical, strip light, lamp G (S2)', 'phys_t1S2': 'physical, strip light, lamp G (S2)',
       'phys_C1': 'physical, quadratic-start contrast (C1)', 'phys_t1C1': 'physical, quadratic-start contrast (C1)'}

R = {t: np.load(OUT/(f'{t}.npz' if t.startswith('phys_') else f'subpix_{t}.npz'))
     for t in TAGS}
z = R[TAGS[0]]
rows, cols, X = z['rows'], z['cols'], z['test_recorded']
VISIT = str(z['test']) if 'test' in z.files else 'wasp39'
NAME = {'wasp39': 'WASP-39 out of transit', 'trappist1new': 'TRAPPIST-1, jw09256 o013 (not trained)'}.get(VISIT, VISIT)
SHORT = 'w39' if VISIT == 'wasp39' else VISIT
g = np.arange(1, X.shape[0] + 1)
fig, ax = plt.subplots(2*len(ROWS), len(COLS), figsize=(3.6*len(COLS), 3.3*len(ROWS)), sharex=True,
                       gridspec_kw=dict(height_ratios=[2.2, 1]*len(ROWS), hspace=0.35, wspace=0.35))
for q, r in enumerate(ROWS):                      # detector rows down the page, columns across
    i = list(rows).index(r)
    for m, col in enumerate(COLS):
        j = list(cols).index(col)
        a, b = ax[2*q, m], ax[2*q + 1, m]
        a.plot(g, X[:, i, j]/1e3, 'o', color=INK, ms=7, label='data (recorded)', zorder=3)
        b.axhline(0, color='0.6', lw=0.8)
        for t, c, ls in zip(TAGS, COL, ('-', '--', ':')):
            S = R[t]['test_model']
            a.plot(g, S[:, i, j]/1e3, ls, color=c, lw=2, label=f'{LAB.get(t, t)} ({t})')
            b.plot(g, S[:, i, j] - X[:, i, j], ls, marker='o', color=c, lw=2, ms=5)
        a.set_title(f'row {r}, column {col}', fontsize=10)
        if m == 0:
            a.set_ylabel('counts (kDN)')
            b.set_ylabel('model - data (DN)')
        if q == len(ROWS) - 1:
            b.set_xlabel('group')
        b.set_xticks(g)
        for s_ in (a, b):
            s_.spines[['top', 'right']].set_visible(False)
fig.subplots_adjust(top=0.95)
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc='upper center', ncol=len(TAGS) + 1, frameon=False,
           fontsize=9, bbox_to_anchor=(0.5, 0.985))
fig.suptitle(f'{NAME}, held out: recorded counts up the ramp, model and data; '
             'below, model minus data', fontsize=12, y=1.0)
out = Path('prism_multi/doc/pixel')/f'compare_{"_".join(TAGS)}_{SHORT}.png'
fig.savefig(out, dpi=110, bbox_inches='tight')
print('saved', out)
