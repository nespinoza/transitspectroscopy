"""Test of the curve hypothesis with the same juliet model: our estimator with the CRDS 0024 mean curve,
without and with the slope factor, against the lamp-curve spectrum, the published light curves and SOSS.
Run from validation/. Output: runs/wasp39/juliet/crds_compare.txt, figure.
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
        rows.append((c, np.median(d), np.diff(np.percentile(d, [16, 84]))[0]/2, np.median(p[f'q1_{J}'])))
    return np.array(rows)


lc = np.load(OUT/'lc_crds.npz')
kap = lc['kappa_fit']
R = load('crds')                       # no factor
K = R.copy()
K[:, 1] = R[:, 1]/kap
K[:, 2] = R[:, 2]/kap
O, Sx = load('prism'), load('soss')
LIT = {k: load(k) for k in ('firefly', 'eureka', 'tshirt', 'tiberius', 'carter')}
BANDS = ((0.62, 0.86), (0.86, 1.32), (1.32, 1.64), (1.64, 2.06), (2.06, 2.5), (2.5, 2.8), (2.8, 3.2), (3.2, 3.6), (3.6, 4.0), (4.0, 4.34))


def wm(A, lo, hi):
    m = (A[:, 0] >= lo) & (A[:, 0] < hi)
    w = 1/A[m, 2]**2
    return (A[m, 1]*w).sum()/w.sum() if m.sum() else np.nan


L = [f'{"":34s}' + ' '.join(f'{a:.2f}-{b:.2f}' for a, b in BANDS)]
base = [wm(O, *b) for b in BANDS]
L.append(f'{"lamp curve + factor, absolute":34s}' + ' '.join(f'{x:9.0f}' for x in base))
L.append('\nminus lamp curve + factor (ppm)')
rows = [('CRDS curve, no factor', R), ('CRDS curve + factor', K), ('SOSS', Sx)] + list(LIT.items())
for n, A in rows:
    L.append(f'{n:34s}' + ' '.join((f'{wm(A, *b) - x:+9.0f}' if np.isfinite(wm(A, *b)) else '        .') for b, x in zip(BANDS, base)))
med = {k: np.array([wm(LIT[k], *b) for b in BANDS]) for k in ('firefly', 'eureka', 'tshirt')}
grp = np.mean(list(med.values()), axis=0)
L.append('\nminus the mean of FIREFLy, Eureka, T-shirt (ppm)')
for n, A in (('CRDS curve, no factor', R), ('CRDS curve + factor', K), ('lamp curve + factor', O), ('Tiberius', LIT['tiberius']), ('Carter refitted', LIT['carter'])):
    L.append(f'{n:34s}' + ' '.join(f'{wm(A, *b) - g:+9.0f}' for b, g in zip(BANDS, grp)))
L.append('\nfactor per band ' + ' '.join(f'{np.median(kap[(R[:, 0] >= a) & (R[:, 0] < b)]):.4f}' for a, b in BANDS))
d = K[:, 1] - O[:, 1]
L.append(f'\nCRDS + factor minus lamp + factor per bin: mean {d.mean():+.0f}, rms {d.std():.0f}; 0.86-2.06 um rms {d[(O[:, 0] > 0.86) & (O[:, 0] < 2.06)].std():.0f}; 2.8-4 um rms {d[(O[:, 0] > 2.8) & (O[:, 0] < 4)].std():.0f}')
for n, A in (('firefly', LIT['firefly']), ('eureka', LIT['eureka']), ('tshirt', LIT['tshirt']), ('tiberius', LIT['tiberius'])):
    com, ia, ib = np.intersect1d(R[:, 0].round(2), A[:, 0].round(2), return_indices=True)
    m = (com >= 2.8) & (com < 4.0)
    L.append(f'2.8-4 um per bin, {n}: minus CRDS no factor mean {np.mean(A[ib, 1][m] - R[ia, 1][m]):+4.0f} rms {np.std(A[ib, 1][m] - R[ia, 1][m]):3.0f}; minus lamp + factor mean {np.mean(A[ib, 1][m] - O[ia, 1][m]):+4.0f} rms {np.std(A[ib, 1][m] - O[ia, 1][m]):3.0f}')
L.append('\nagainst SOSS, 0.04 um bins: mean, scatter (expected), chi2 about a constant, p')
for n, A in (('lamp + factor', O), ('CRDS, no factor', R), ('CRDS + factor', K)):
    com, ia, ib = np.intersect1d(A[:, 0].round(2), Sx[:, 0].round(2), return_indices=True)
    row = []
    for lo, hi in ((0.86, 2.06), (0.94, 1.5), (2.06, 2.8)):
        m = (com > lo) & (com < hi)
        x, e = A[ia, 1][m] - Sx[ib, 1][m], np.hypot(A[ia, 2][m], Sx[ib, 2][m])
        w = 1/e**2
        mu = (x*w).sum()/w.sum()
        ch = ((x - mu)**2*w).sum()
        row.append(f'{lo}-{hi}: {mu:+4.0f} {x.std():3.0f}({np.median(e):3.0f}) {ch:5.1f}/{m.sum() - 1} p{chi2_dist.sf(ch, m.sum() - 1):.3f}')
    L.append(f'  {n:16s} ' + ' | '.join(row))
txt = '\n'.join(L)
print(txt)
(OUT/'crds_compare.txt').write_text(txt + '\n')
SURFACE, INK2, GRID = '#fcfcfb', '#52514e', '#e4e3df'
plt.rcParams.update({'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE, 'font.size': 11,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID,
                     'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'axes.titlesize': 12, 'axes.titlelocation': 'left'})
edges = np.round(np.arange(0.60, 4.3601, 0.12), 2)
c = 0.5*(edges[:-1] + edges[1:])


def rb(A):
    return np.array([wm(A, a, b) for a, b in zip(edges[:-1], edges[1:])])


fig, ax = plt.subplots(figsize=(12, 5.6))
po = rb(O)
gp = np.mean([rb(LIT[k]) for k in ('firefly', 'eureka', 'tshirt')], axis=0)
ax.fill_between(c, np.min([rb(LIT[k]) for k in ('firefly', 'eureka', 'tshirt')], axis=0) - po,
                np.max([rb(LIT[k]) for k in ('firefly', 'eureka', 'tshirt')], axis=0) - po, color='#cfcdc7', alpha=0.7, label='published curves: FIREFLy, Eureka, T-shirt (range)')
ax.plot(c, rb(LIT['tiberius']) - po, marker='D', ms=4, lw=0.9, color='#b0468a', label='Tiberius')
ax.plot(c, rb(R) - po, marker='o', ms=6, lw=2, color='#2a78d6', label='our estimator, CRDS curve, no slope factor')
ax.plot(c, rb(K) - po, marker='^', ms=6, lw=2, color='#2e9e8f', label='our estimator, CRDS curve + slope factor')
s_ = rb(Sx)
ax.plot(c, s_ - po, marker='s', ms=6, lw=1.4, color='#d9711c', label='SOSS')
ax.axhline(0, color=INK2, lw=1)
ax.set_ylim(-400, 600)
ax.set_xlabel('wavelength (micron)')
ax.set_ylabel('minus our lamp-curve spectrum (ppm)')
ax.set_title('WASP-39 b, same juliet model throughout; 0.12 micron bins')
ax.legend(loc='upper left', fontsize=9, ncol=2)
fig.tight_layout()
fig.savefig('prism_multi/doc/brainstorm/fig_w39_crds_test.png', dpi=130)
