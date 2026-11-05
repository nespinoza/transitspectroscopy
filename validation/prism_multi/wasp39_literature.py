"""WASP-39 b: our juliet PRISM spectrum and the four Rustamkulov et al. (2023) PRISM reductions, each
compared with the same SOSS reference, plus a figure. The published spectra are binned onto wider common
bins (inverse-variance mean of points with centres in the bin); one level per band is removed since
each study fixes its own orbit. Run from validation/ with the directory of the Zenodo 7388032
transit_spectra/ folder as argument.
"""
import sys
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

base = Path(sys.argv[1])
z = np.load('runs/wasp39/juliet/spectra.npz', allow_pickle=True)
P, S = z['prism'], z['soss']
LIT = {}
for name in ('Eureka', 'FIREFLy', 'Tiberius', 'Tshirt'):
    with h5py.File(base/f'{name}_transit_spec.h5', 'r') as f:
        w = f['wavelength'][()]
        o = np.argsort(w)
        LIT[name] = (w[o], 1e6*f['transit_depth'][()][o], 1e6*f['transit_depth_uncertainty'][()][o])


def rebin(w, d, e, edges):
    c, v, er, n = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (w >= lo) & (w < hi) & np.isfinite(d)
        if not m.any():
            c.append(0.5*(lo + hi)), v.append(np.nan), er.append(np.nan), n.append(0)
            continue
        wt = 1/e[m]**2
        c.append(0.5*(lo + hi)), v.append((d[m]*wt).sum()/wt.sum()), er.append(wt.sum()**-0.5), n.append(m.sum())
    return np.array(c), np.array(v), np.array(er), np.array(n)


for w, *_ in LIT.values():
    d_ = np.diff(w)
    print(f'published grid: {len(w)} points, spacing near 1.2 um {np.median(d_[(w[:-1] > 1) & (w[:-1] < 1.4)]):.3f}, near 2 um {np.median(d_[(w[:-1] > 1.9) & (w[:-1] < 2.1)]):.3f}, near 3.5 um {np.median(d_[(w[:-1] > 3.3) & (w[:-1] < 3.7)]):.3f}')
for step in (0.12, 0.20):
    edges = np.round(np.arange(0.60, 4.3601, step), 2)
    o = rebin(P[:, 0], P[:, 1], P[:, 3], edges)
    s = rebin(S[S[:, 0] < 2.8, 0], S[S[:, 0] < 2.8, 1], S[S[:, 0] < 2.8, 3], edges)
    print(f'\nbins of {step} um: difference from SOSS, one level removed per band; scatter (expected from errors); level')
    for lo, hi in ((0.6, 0.86), (0.86, 2.06), (0.96, 1.5), (2.06, 2.8), (0.6, 2.8)):
        m = (o[0] > lo) & (o[0] < hi) & np.isfinite(s[1])
        row = []
        for name, sp in [('ours', o)] + [(k, rebin(*v, edges)) for k, v in LIT.items()]:
            g = m & np.isfinite(sp[1])
            d = sp[1][g] - s[1][g]
            e = np.hypot(sp[2][g], s[2][g])
            wt = 1/e**2
            mu = (d*wt).sum()/wt.sum()
            chi = ((d - mu)**2*wt).sum()
            row.append(f'{name} {d.std():4.0f} ({np.median(e):3.0f}) {mu:+5.0f} chi2 {chi:5.1f}/{g.sum() - 1}')
        print(f'  {lo}-{hi} ({m.sum():2d}): ' + ' | '.join(row))
    print('  against our PRISM, one level removed:')
    for lo, hi in ((0.6, 0.86), (0.86, 2.06), (0.96, 1.5), (2.06, 2.8), (2.8, 4.36), (0.6, 4.36)):
        m = (o[0] > lo) & (o[0] < hi)
        row = []
        for k, v in LIT.items():
            sp = rebin(*v, edges)
            g = m & np.isfinite(sp[1]) & np.isfinite(o[1])
            d = o[1][g] - sp[1][g]
            e = np.hypot(sp[2][g], o[2][g])
            wt = 1/e**2
            mu = (d*wt).sum()/wt.sum()
            row.append(f'{k} {d.std():4.0f} ({np.median(e):3.0f}) {mu:+5.0f}')
        print(f'  {lo}-{hi} ({m.sum():2d}): ' + ' | '.join(row), flush=True)
edges = np.round(np.arange(0.60, 4.3601, 0.08), 2)
o = rebin(P[:, 0], P[:, 1], P[:, 3], edges)
s = rebin(S[S[:, 0] < 2.8, 0], S[S[:, 0] < 2.8, 1], S[S[:, 0] < 2.8, 3], edges)
INK2, GRID, SURFACE = '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE, 'font.size': 11,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID,
                     'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'axes.titlesize': 12, 'axes.titlelocation': 'left'})
fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7.4), sharex=True, gridspec_kw=dict(height_ratios=[2, 1.25]))
CAT = {'Eureka': ('#8a5fbf', '^'), 'FIREFLy': ('#2e9e8f', 'v'), 'Tiberius': ('#b0468a', 'D'), 'Tshirt': ('#7a8a2e', 'P')}
ref = (o[0] < 2.8) & np.isfinite(s[1])
for k, (col, mk) in CAT.items():
    sp = rebin(*LIT[k], edges)
    off = np.nanmedian(sp[1][ref] - s[1][ref])
    a1.plot(sp[0], sp[1] - off, marker=mk, ms=4.5, lw=0.8, color=col, label=f'{k} (shifted by {-off:+.0f} ppm)')
    a2.plot(sp[0][ref], sp[1][ref] - off - s[1][ref], marker=mk, ms=4.5, lw=0.8, color=col, label=k)
off = np.nanmedian(o[1][ref] - s[1][ref])
a1.errorbar(s[0], s[1], s[2], ls='none', marker='s', ms=6, color='#d9711c', label='SOSS, this work', zorder=4)
a1.errorbar(o[0], o[1] - off, o[2], ls='none', marker='o', ms=6, color='#2a78d6', label=f'PRISM, this work (shifted by {-off:+.0f} ppm)', zorder=5)
a2.plot(o[0][ref], o[1][ref] - off - s[1][ref], marker='o', ms=6, lw=2, color='#2a78d6', label='this work', zorder=5)
a2.axhline(0, color=INK2, lw=1)
a2.axvspan(0.96, 1.5, color='#f0efec', zorder=0)
a2.set_ylim(-1200, 800)
a1.set_ylabel('transit depth (ppm)')
a2.set_ylabel('PRISM minus SOSS (ppm)')
a2.set_xlabel('wavelength (micron); shaded: the two-read columns of this work')
a1.set_title('WASP-39 b: PRISM reductions of Rustamkulov et al. (2023) and this work, 0.08 micron bins')
a1.legend(loc='upper center', ncol=2, fontsize=9)
a2.legend(loc='lower right', ncol=5, fontsize=9)
fig.tight_layout()
fig.savefig('prism_multi/doc/brainstorm/fig_w39_literature.png', dpi=130)
