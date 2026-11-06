"""Impact of the zero point and of the JWST pipeline ramp fit, all with the lamp curve and the same juliet
model: depth change per band, errors, agreement with SOSS, figure. Run from validation/.
Output: runs/wasp39/juliet/zero_compare.txt.
"""
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import chi2 as chi2_dist

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path('runs/wasp39/juliet')
J = 'JW'


def load(inst):
    z = np.load(OUT/f'lc_{inst}.npz')
    rows = []
    for i, c in enumerate(z['centres']):
        p = np.load(OUT/f'post_{inst}_{i}.npz')
        d = 1e6*p['p_p1']**2
        rows.append((c, np.median(d), np.diff(np.percentile(d, [16, 84]))[0]/2, np.median(p[f'sigma_w_{J}']), 1e6*np.median(p[f'GP_sigma_{J}']), np.median(p[f'q1_{J}'])))
    return np.array(rows), np.array(z['kappa_fit']) if 'kappa_fit' in z.files else None


O, _ = load('prism')
Sx, _ = load('soss')
A1, k1 = load('slopes')
A2, k2 = load('stcalcol')
A3, _ = load('stcalfix')


def fac(A, k):
    B = A.copy()
    B[:, 1:3] = A[:, 1:3]/k[:, None]
    return B


V = {'zero point + factor (current)': O, 'free intercept, no factor': A1, 'free intercept + factor': fac(A1, k1),
     'pipeline fit, column limit, no factor': A2, 'pipeline fit, column limit + factor': fac(A2, k2),
     'pipeline fit, per-pixel limit': A3}
BANDS = ((0.62, 0.86), (0.86, 1.32), (1.32, 1.64), (1.64, 2.06), (2.06, 2.5), (2.5, 2.8), (2.8, 3.2), (3.2, 3.6), (3.6, 4.0), (4.0, 4.34))


def wm(A, lo, hi):
    m = (A[:, 0] >= lo) & (A[:, 0] < hi)
    w = 1/A[m, 2]**2
    return (A[m, 1]*w).sum()/w.sum()


L = [f'{"":38s}' + ' '.join(f'{a:.2f}-{b:.2f}' for a, b in BANDS)]
L.append('mean depth, minus current (ppm)')
for n, A in V.items():
    L.append(f'{n:38s}' + ' '.join(f'{wm(A, *b) - wm(O, *b):+9.0f}' for b in BANDS))
L.append('\nmedian depth error (ppm)')
for n, A in V.items():
    L.append(f'{n:38s}' + ' '.join(f'{np.median(A[(A[:, 0] >= a) & (A[:, 0] < b), 2]):9.0f}' for a, b in BANDS))
L.append('\nagainst SOSS, 0.04 um bins: weighted mean, scatter (expected), chi2 about a constant, p')
for n, A in V.items():
    com, ia, ib = np.intersect1d(A[:, 0].round(2), Sx[:, 0].round(2), return_indices=True)
    row = []
    for lo, hi in ((0.86, 2.06), (0.94, 1.5), (1.5, 2.06), (2.06, 2.8)):
        m = (com > lo) & (com < hi)
        x, e = A[ia, 1][m] - Sx[ib, 1][m], np.hypot(A[ia, 2][m], Sx[ib, 2][m])
        w = 1/e**2
        mu = (x*w).sum()/w.sum()
        ch = ((x - mu)**2*w).sum()
        row.append(f'{lo}-{hi}: {mu:+5.0f} {x.std():4.0f}({np.median(e):3.0f}) {ch:6.1f}/{m.sum() - 1} p{chi2_dist.sf(ch, m.sum() - 1):.3f}')
    L.append(f'  {n:38s} ' + ' | '.join(row))
L.append('\n0.2 um bins, 0.86-2.06 um, against SOSS: scatter (expected)')
for n, A in V.items():
    com, ia, ib = np.intersect1d(A[:, 0].round(2), Sx[:, 0].round(2), return_indices=True)
    m = (com > 0.86) & (com < 2.06)
    x, e = A[ia, 1][m] - Sx[ib, 1][m], np.hypot(A[ia, 2][m], Sx[ib, 2][m])
    k = len(x)//5
    L.append(f'  {n:38s} {x[:k*5].reshape(k, 5).mean(1).std():4.0f} ({np.median(np.sqrt((e[:k*5]**2).reshape(k, 5).sum(1))/5):.0f})')
two = (O[:, 0] > 0.94) & (O[:, 0] < 1.5)
L.append('\nper bin against current, two-group band and 2.8-4 um: mean, rms of the difference')
red = (O[:, 0] >= 2.8) & (O[:, 0] < 4)
for n, A in V.items():
    d = A[:, 1] - O[:, 1]
    L.append(f'  {n:38s} {d[two].mean():+5.0f} {d[two].std():4.0f} | {d[red].mean():+5.0f} {d[red].std():4.0f}')
txt = '\n'.join(L)
print(txt)
(OUT/'zero_compare.txt').write_text(txt + '\n')
SURFACE, INK2, GRID = '#fcfcfb', '#52514e', '#e4e3df'
plt.rcParams.update({'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE, 'font.size': 11,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID,
                     'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'axes.titlesize': 12, 'axes.titlelocation': 'left'})
edges = np.round(np.arange(0.60, 4.3601, 0.08), 2)
c = 0.5*(edges[:-1] + edges[1:])
rb = lambda A: np.array([wm(A, a, b) for a, b in zip(edges[:-1], edges[1:])])
fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(12, 9.2), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1.2, 1]))
base = rb(O)
ss = np.full(len(c), np.nan)
s_ok = c < 2.8
ss[s_ok] = rb(Sx[Sx[:, 0] < 2.8])[s_ok] if False else np.array([wm(Sx, a, b) for a, b in zip(edges[:-1][s_ok], edges[1:][s_ok])])
for n, col, mk in (('free intercept + factor', '#2e9e8f', '^'), ('pipeline fit, column limit + factor', '#8a5fbf', 'D')):
    a1.plot(c, rb(V[n]) - base, marker=mk, ms=5, lw=1.6, color=col, label=n)
a1.plot(c, ss - base, marker='s', ms=5, lw=1, color='#d9711c', label='SOSS')
a1.axhline(0, color=INK2, lw=1)
a1.axvspan(0.94, 1.5, color='#f0efec', zorder=0)
a1.set_ylim(-400, 500)
a1.set_ylabel('minus current (ppm)')
a1.set_title('Depth change against the current method (zero point + factor); 0.08 micron bins; shaded: two usable groups')
a1.legend(ncol=3, loc='upper right', fontsize=9)
a2.plot(c, rb(V['pipeline fit, per-pixel limit']) - base, marker='o', ms=5, lw=1.6, color='#b0468a', label='pipeline fit, per-pixel limit')
a2.axhline(0, color=INK2, lw=1)
a2.axvspan(0.94, 1.5, color='#f0efec', zorder=0)
a2.set_ylabel('minus current (ppm)')
a2.legend(loc='upper right', fontsize=9)
for n, col, mk in (('zero point + factor (current)', '#2a78d6', 'o'), ('free intercept + factor', '#2e9e8f', '^'), ('pipeline fit, column limit + factor', '#8a5fbf', 'D')):
    a3.plot(V[n][:, 0], V[n][:, 2], marker=mk, ms=3.5, lw=1.2, color=col, label=n)
a3.set_ylim(0, 300)
a3.set_ylabel('depth error (ppm)')
a3.set_xlabel('wavelength (micron)')
a3.axvspan(0.94, 1.5, color='#f0efec', zorder=0)
fig.tight_layout()
fig.savefig('prism_multi/doc/brainstorm/fig_w39_zero.png', dpi=130)
