"""Observed against linear counts for the brightest pixel of a held-out visit and its 8 neighbours,
for fits of pixel_subpix.py (earlier model) and pixel_phys.py (physical model), as in pixel_plots.py.

Linear counts are the fitted light times the time (group 1 shortened by the first-group factor).
'Curve only' is the response alone, with nothing moving between pixels: the lamp curve for the
earlier model, the fitted Chebyshev response G for the physical model (each plus its offset).
  python prism_multi/pixel_linear_obs.py <tag>[,<tag>...] [row column]   (from validation/)
  tags: subpix_<tag> or phys_<tag> file stems in runs/prism_multi/pixel
Output: prism_multi/doc/pixel/linobs_<tags>_<visit>.png
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, 'prism_multi')
import prism_colsum_lc as C  # noqa: E402

TAGS = sys.argv[1].split(',')
OUT = Path('runs/prism_multi/pixel')
LAMP = C.own_curve('lamp')
NREF = 7e4
INK = '#222222'
COLOR = lambda t: '#0072B2' if t.startswith('subpix') else '#D55E00'   # as pixel_compare_plot.py


def unlamp(Q):
    """Recorded counts whose lamp-linearised value is Q (Newton)."""
    x = np.array(Q, float)
    for _ in range(30):
        d = (LAMP(x + 1.) - LAMP(x - 1.))/2.
        x = x - (LAMP(x) - Q)/d
    return x


def cheb_H(x):
    T = [np.ones_like(x), x]
    for _ in range(5):
        T.append(2*x*T[-1] - T[-2])
    return np.stack([T[k] - (-1)**k - (-1)**(k - 1)*k**2*(x + 1) for k in range(2, 7)], -1)


def first_group(stem, z):
    if 'test_fg' in z.files:
        return float(z['test_fg'])
    for ln in open(OUT/f'{stem}.log'):
        if 'held-out' in ln and 'first group' in ln:
            return float(ln.rsplit('first group ', 1)[1].split()[0])
    return 1.


M = {}
for t in TAGS:
    z = np.load(OUT/f'{t}.npz')
    f1 = first_group(t, z)
    f1 = 1 + 0.01*f1 if abs(f1) < 5 and t.startswith('subpix') else f1     # subpix stores the % offset
    if t.startswith('phys'):
        a = z['h'][:5]
        curve = lambda Q, a=a: Q + cheb_H(2*Q/NREF - 1) @ a
        lab = {'phys_k1': 'physical model (k1)', 'phys_t1k1': 'physical model (k1)',
               'phys_f1': 'physical model, family offsets (f1)',
               'phys_S2': 'physical model, strip light, lamp G (S2)', 'phys_t1S2': 'physical model, strip light, lamp G (S2)'}.get(t, t)
    else:
        curve = unlamp
        lab = {'subpix_flatW': 'earlier model, moving boundaries (flatW)',
               'subpix_t1flatW': 'earlier model, moving boundaries (flatW)'}.get(t, t)
    M[t] = dict(z=z, f1=f1, curve=curve, lab=lab)
z0 = M[TAGS[0]]['z']
rows, cols, X = z0['rows'], z0['cols'], z0['test_recorded']
ng = X.shape[0]
visit = str(z0['test']) if 'test' in z0.files else 'wasp39'
if len(sys.argv) > 3:
    ir, ic = list(rows).index(int(sys.argv[2])), list(cols).index(int(sys.argv[3]))
else:
    lam = M[TAGS[0]]['z']['test_light']
    ir, ic = np.unravel_index(np.argmax(np.where(np.abs(rows - 15)[:, None] <= 2, lam, 0)), lam.shape)
    ic = int(np.clip(ic, 1, len(cols) - 2))
NAME = {'wasp39': 'WASP-39 out of transit (held out)',
        'trappist1new': 'TRAPPIST-1, jw09256 o013 (never trained)'}.get(visit, visit)

fig, ax = plt.subplots(3, 3*len(TAGS), figsize=(3.6*3*len(TAGS), 10.0), squeeze=False)
for q, t in enumerate(TAGS):
    d = M[t]
    lam, off, S = d['z']['test_light'], d['z']['test_off'], d['z']['test_model']
    tk = np.arange(1., ng + 1.) - 1 + d['f1']
    tf = np.linspace(0, tk[-1], 200)
    for a_i, dr in enumerate((-1, 0, 1)):
        for a_j, dc in enumerate((-1, 0, 1)):
            a = ax[a_i, 3*q + a_j]
            i, j = ir + dr, ic + dc
            lin = lam[i, j]*tk
            top = max(lin.max(), X[:, i, j].max())*1.06/1e3
            a.plot([0, top], [0, top], ':', color='0.45', lw=0.9, label='linear')
            qf = lam[i, j]*tf
            qf = qf[qf <= 66.3e3]                  # up to the wall; the curves are not defined beyond
            a.plot(qf/1e3, (d['curve'](qf) + off[i, j])/1e3, '--', color='#E69F00', lw=1.4,
                   label='curve only (no sharing), up to the wall')
            a.plot(np.r_[0, lin]/1e3, np.r_[off[i, j], S[:, i, j]]/1e3, '-', color=COLOR(t), lw=2, label='model')
            a.plot(lin/1e3, X[:, i, j]/1e3, 'o', color=INK, ms=5, label='observed', zorder=3)
            a.set_xlim(0, top)
            a.set_ylim(0, top*1.02)
            mid = dr == 0 and dc == 0
            a.set_title(f'row {rows[i]}, column {cols[j]}' + ('  (brightest)' if mid else ''), fontsize=9.5)
            if a_i == 2:
                a.set_xlabel('linear counts: fitted light × time (kDN)', fontsize=9)
            if a_j == 0:
                a.set_ylabel('observed counts (kDN)', fontsize=9)
            if mid:
                a.legend(fontsize=7.5, frameon=False, loc='upper left')
            a.spines[['top', 'right']].set_visible(False)
    ax[0, 3*q + 1].text(0.5, 1.22, d['lab'], transform=ax[0, 3*q + 1].transAxes, ha='center', fontsize=11,
                        color=COLOR(t), fontweight='bold')
fig.suptitle(f'{NAME}: observed against linear counts, {ng} groups; the brightest pixel and its neighbours',
             fontsize=12, y=1.02)
fig.tight_layout()
o = Path('prism_multi/doc/pixel')/f'linobs_{"_".join(TAGS)}_{visit}.png'
fig.savefig(o, dpi=110, bbox_inches='tight')
print('saved', o)
