"""Published PRISM light curves fitted with our juliet model, against our PRISM, against SOSS, and against
the spectra as published. Band means, per-bin statistics, figure. Run from validation/ with the folder of
published spectra as argument. Output: runs/wasp39/juliet/lit_compare.txt and spectra_lit.npz.
"""
import csv
import sys
from pathlib import Path

import h5py
import matplotlib
import numpy as np
from scipy.stats import chi2 as chi2_dist

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path('runs/wasp39/juliet')
base = Path(sys.argv[1])
J = 'JW'
NAMES = {'firefly': 'FIREFLy', 'eureka': 'Eureka', 'tshirt': 'Tshirt', 'tiberius': 'Tiberius'}


def load(inst):
    z = np.load(OUT/f'lc_{inst}.npz')
    rows = []
    for i, c in enumerate(z['centres']):
        f = OUT/f'post_{inst}_{i}.npz'
        if not f.exists():
            continue
        p = np.load(f)
        d = 1e6*p['p_p1']**2
        rows.append((c, np.median(d), np.diff(np.percentile(d, [16, 84]))[0]/2, np.median(p[f'q1_{J}']), np.median(p[f'q2_{J}']),
                     np.median(p[f'sigma_w_{J}']), 1e6*np.median(p[f'GP_sigma_{J}']), np.median(p[f'GP_rho_{J}']), 1e6*float(p['err']),
                     np.median(p[f'rampA_{J}'])*1e6, np.median(p[f'ramptau_{J}'])))
    return np.array(rows)


def wm(c, d, e, lo, hi):
    m = (c >= lo) & (c < hi) & np.isfinite(d)
    return (d[m]/e[m]**2).sum()/(1/e[m]**2).sum() if m.sum() else np.nan


S = {k: load(k) for k in ('prism', 'soss', *NAMES, 'carter')}
np.savez(OUT/'spectra_lit.npz', **S)
PUB = {}
for n in NAMES.values():
    with h5py.File(base/f'x/transit_spectra/{n}_transit_spec.h5', 'r') as f:
        PUB[n] = (f['wavelength'][()], 1e6*f['transit_depth'][()], 1e6*f['transit_depth_uncertainty'][()])
r = list(csv.DictReader(open(base/'bm/Fit_LimbDarkening__NIRSpec_PRISM__bins_scale5.csv')))
pp = np.array([float(x['rp/rs']) for x in r])
PUB['Carter'] = (np.array([float(x['wave']) for x in r]), 1e6*pp**2, 1e6*pp*np.array([float(x['rp/rs_err_low']) + float(x['rp/rs_err_hih']) for x in r]))
BANDS = ((0.62, 0.86), (0.86, 1.32), (1.32, 1.64), (1.64, 2.06), (2.06, 2.5), (2.5, 2.8), (2.8, 3.2), (3.2, 3.6), (3.6, 4.0), (4.0, 4.34))
L = [f'{"":22s}' + ' '.join(f'{a:.2f}-{b:.2f}' for a, b in BANDS)]
O = S['prism']
ours = [wm(O[:, 0], O[:, 1], O[:, 2], *b) for b in BANDS]
L.append(f'{"our PRISM, absolute":22s}' + ' '.join(f'{x:9.0f}' for x in ours))
L.append('\nsame juliet model, minus our PRISM (ppm)')
for k in ('soss', *NAMES, 'carter'):
    A = S[k]
    L.append(f'{k:22s}' + ' '.join((f'{wm(A[:, 0], A[:, 1], A[:, 2], *b) - o:+9.0f}' if np.isfinite(wm(A[:, 0], A[:, 1], A[:, 2], *b)) else '        .') for b, o in zip(BANDS, ours)))
L.append('\nas published, minus our PRISM (ppm)')
for k, (c, d, e) in PUB.items():
    L.append(f'{k:22s}' + ' '.join((f'{wm(c, d, e, *b) - o:+9.0f}' if np.isfinite(wm(c, d, e, *b)) else '        .') for b, o in zip(BANDS, ours)))
L.append('\nsame juliet model minus as published, same reduction (ppm)')
for k, n in (*NAMES.items(), ('carter', 'Carter')):
    A = S[k]
    c, d, e = PUB[n]
    L.append(f'{n:22s}' + ' '.join((f'{wm(A[:, 0], A[:, 1], A[:, 2], *b) - wm(c, d, e, *b):+9.0f}' if np.isfinite(wm(c, d, e, *b)) else '        .') for b in BANDS))
L.append('\nPRISM minus SOSS on the 0.04 um bins, same juliet model: weighted mean, scatter (expected), chi2 about a constant, p; about a cubic')
Sx = S['soss']
for k in ('prism', *NAMES):
    A = S[k]
    com, ia, ib = np.intersect1d(A[:, 0].round(2), Sx[:, 0].round(2), return_indices=True)
    row = []
    for lo, hi in ((0.62, 0.86), (0.86, 2.06), (0.94, 1.5), (2.06, 2.8)):
        m = (com > lo) & (com < hi)
        d, e = A[ia, 1][m] - Sx[ib, 1][m], np.hypot(A[ia, 2][m], Sx[ib, 2][m])
        w = 1/e**2
        mu = (d*w).sum()/w.sum()
        ch = ((d - mu)**2*w).sum()
        cb = d - np.polyval(np.polyfit(com[m], d, 3), com[m]) if m.sum() > 6 else d*np.nan
        row.append(f'{lo}-{hi}: {mu:+4.0f}+-{w.sum()**-0.5:2.0f} {d.std():3.0f}({np.median(e):3.0f}) {ch:5.1f}/{m.sum() - 1} p{chi2_dist.sf(ch, m.sum() - 1):.3f} c{np.nanstd(cb):3.0f}')
    L.append(f'  {k:9s} ' + ' | '.join(row))
L.append('\n0.2 um bins, 0.86-2.06 um, against SOSS: scatter (expected)')
for k in ('prism', *NAMES):
    A = S[k]
    com, ia, ib = np.intersect1d(A[:, 0].round(2), Sx[:, 0].round(2), return_indices=True)
    m = (com > 0.86) & (com < 2.06)
    d, e = A[ia, 1][m] - Sx[ib, 1][m], np.hypot(A[ia, 2][m], Sx[ib, 2][m])
    n = len(d)//5
    L.append(f'  {k:9s} {d[:n*5].reshape(n, 5).mean(1).std():.0f} ({np.median(np.sqrt((e[:n*5]**2).reshape(n, 5).sum(1))/5):.0f})')
L.append('\nour PRISM against each reduction per 0.04 um bin, same model: rms of the difference and of depth change we would expect from errors alone is not defined (shared photons)')
for k in NAMES:
    A = S[k]
    com, ia, ib = np.intersect1d(A[:, 0].round(2), O[:, 0].round(2), return_indices=True)
    row = []
    for lo, hi in ((0.86, 2.06), (2.06, 2.8), (2.8, 4.0), (4.0, 4.34)):
        m = (com >= lo) & (com < hi)
        d = O[ib, 1][m] - A[ia, 1][m]
        row.append(f'{lo}-{hi}: mean {d.mean():+4.0f} rms {d.std():3.0f}')
    L.append(f'  {k:9s} ' + ' | '.join(row))
L.append('\nmedian in band: q1; depth error')
for k in ('prism', *NAMES, 'carter'):
    A = S[k]
    L.append(f'  {k:9s} ' + ' '.join(f'{np.median(A[(A[:, 0] >= a) & (A[:, 0] < b), 3]):.3f}/{np.median(A[(A[:, 0] >= a) & (A[:, 0] < b), 2]):3.0f}' for a, b in BANDS))
txt = '\n'.join(L)
print(txt)
(OUT/'lit_compare.txt').write_text(txt + '\n')
SURFACE, INK2, GRID = '#fcfcfb', '#52514e', '#e4e3df'
plt.rcParams.update({'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE, 'font.size': 11,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID,
                     'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'axes.titlesize': 12, 'axes.titlelocation': 'left'})
edges = np.round(np.arange(0.60, 4.3601, 0.12), 2)


def rb(A):
    c = 0.5*(edges[:-1] + edges[1:])
    v, e = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (A[:, 0] >= a) & (A[:, 0] < b)
        if m.sum():
            w = 1/A[m, 2]**2
            v.append((A[m, 1]*w).sum()/w.sum()), e.append(w.sum()**-0.5)
        else:
            v.append(np.nan), e.append(np.nan)
    return c, np.array(v), np.array(e)


CAT = {'firefly': ('#2e9e8f', 'v'), 'eureka': ('#8a5fbf', '^'), 'tshirt': ('#7a8a2e', 'P'), 'tiberius': ('#b0468a', 'D'), 'carter': ('#6b6a66', 'X')}
fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7.8), sharex=True, gridspec_kw=dict(height_ratios=[2, 1.3]))
c, po, eo = rb(O)
cs, ps, es = rb(Sx)
for k, (col, mk) in CAT.items():
    _, v, _ = rb(S[k])
    lab = NAMES.get(k, 'Carter et al.')
    a1.plot(c, v, marker=mk, ms=5, lw=0.8, color=col, label=lab)
    a2.plot(c, v - po, marker=mk, ms=5, lw=0.8, color=col, label=f'{lab} minus ours')
a1.errorbar(cs, ps, es, ls='none', marker='s', ms=6, color='#d9711c', label='SOSS', zorder=4)
a1.errorbar(c, po, eo, ls='none', marker='o', ms=6, color='#2a78d6', label='PRISM, this work', zorder=5)
a2.plot(cs, ps - po, marker='s', ms=6, lw=1.6, color='#d9711c', label='SOSS minus ours')
a2.axhline(0, color=INK2, lw=1)
a2.set_ylim(-500, 600)
a1.set_ylim(20500, 22800)
a1.set_ylabel('transit depth (ppm)')
a2.set_ylabel('difference (ppm)')
a2.set_xlabel('wavelength (micron)')
a1.set_title('WASP-39 b: published PRISM light curves fitted with the same juliet model as ours; 0.12 micron bins')
a1.legend(loc='upper center', ncol=4, fontsize=9)
a2.legend(loc='upper center', ncol=3, fontsize=9)
fig.tight_layout()
fig.savefig('prism_multi/doc/brainstorm/fig_w39_lit_fits.png', dpi=130)
