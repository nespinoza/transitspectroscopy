"""Collects the juliet bin fits of wasp39_juliet.py: spectra table, comparison statistics, and PRISM and
SOSS on the same plot. Bins are 0.04 um, SOSS through the PRISM line profile. Run from validation/.
Output: runs/wasp39/juliet/spectra.npz, stats.txt; prism_multi/doc/brainstorm/fig_w39_juliet.png
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path('runs/wasp39/juliet')
I = 'JW'


def load(inst):
    z = np.load(OUT/f'lc_{inst}.npz')
    rows = []
    for i, c in enumerate(z['centres']):
        f = OUT/f'post_{inst}_{i}.npz'
        if not f.exists():
            continue
        p = np.load(f)
        d = 1e6*p['p_p1']**2
        q = lambda n: float(np.median(p[f'{n}_{I}']))
        rows.append((c, np.median(d), np.std(d), np.diff(np.percentile(d, [16, 84]))[0]/2, q('q1'), q('q2'),
                     q('sigma_w'), 1e6*q('GP_sigma'), q('GP_rho'), q('rampA'), q('ramptau'),
                     1e6*float(p['err']), float(p['elapsed'])))
    return np.array(rows)


COLS = ('wl', 'depth', 'std', 'err', 'q1', 'q2', 'jitter', 'gp_sigma', 'gp_rho', 'rampA', 'ramptau', 'formal', 'elapsed')
P, S = load('prism'), load('soss')
np.savez(OUT/'spectra.npz', columns=COLS, prism=P, soss=S)
lines = [f'bins done: PRISM {len(P)}, SOSS {len(S)}; median seconds per fit {np.median(P[:, 12]):.0f}, {np.median(S[:, 12]):.0f}']
wp, ws = np.round(P[:, 0], 2), np.round(S[:, 0], 2)
com, ip, iss = np.intersect1d(wp, ws, return_indices=True)
d = P[ip, 1] - S[iss, 1]
e = np.hypot(P[ip, 3], S[iss, 3])
for lo, hi in ((0.62, 0.86), (0.86, 2.06), (1.0, 1.32), (0.94, 1.5), (2.06, 2.84), (0.62, 2.84)):
    m = (com > lo) & (com < hi)
    if m.sum() < 5:
        continue
    c = d[m] - np.polyval(np.polyfit(com[m], d[m], 3), com[m])
    lines.append(f'{lo:.2f}-{hi:.2f} um ({m.sum():2d} bins): mean difference {d[m].mean():+5.0f}, rms {d[m].std():4.0f}, rms about a cubic {c.std():4.0f}, '
                 f'expected {np.median(e[m]):3.0f}, chi2 about a cubic {np.sum((c/e[m])**2):5.1f}/{m.sum() - 4}; errors PRISM {np.median(P[ip, 3][m]):3.0f}, SOSS {np.median(S[iss, 3][m]):3.0f}')
for n, (lo, hi) in ((5, (0.86, 2.06)), (5, (2.06, 2.84))):
    m = (com > lo) & (com < hi)
    k = m.sum()//n
    if k < 2:
        continue
    a = d[m][:k*n].reshape(k, n).mean(1)
    b = np.sqrt((e[m][:k*n]**2).reshape(k, n).sum(1))/n
    lines.append(f'0.2 um bins {lo:.2f}-{hi:.2f}: rms {a.std():.0f} about the mean, expected {np.median(b):.0f} (bins treated as independent)')
txt = '\n'.join(lines)
print(txt)
(OUT/'stats.txt').write_text(txt + '\n')
BLUE, ORANGE, INK2, GRID, SURFACE = '#2a78d6', '#d9711c', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE, 'font.size': 12,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID,
                     'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'axes.titlesize': 13, 'axes.titlelocation': 'left'})
fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7.2), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
a1.errorbar(S[:, 0], S[:, 1], S[:, 3], ls='none', marker='s', ms=5, color=ORANGE, label='SOSS (through the PRISM line profile)')
a1.errorbar(P[:, 0], P[:, 1], P[:, 3], ls='none', marker='o', ms=5, color=BLUE, label='PRISM (current model)')
a1.set_ylabel('transit depth (ppm)')
a1.set_title('WASP-39 b with juliet: free limb darkening, exponential trend + GP, free jitter; 0.04 micron bins')
a1.set_ylim(np.nanpercentile(np.r_[P[:, 1], S[:, 1]], 0.5) - 300, np.nanpercentile(np.r_[P[:, 1], S[:, 1]], 99.5) + 300)
a1.legend(loc='upper right')
a2.errorbar(com, d, e, ls='none', marker='o', ms=5, color=BLUE)
a2.axhline(0, color=INK2, lw=1)
a2.set_ylim(-600, 600)
a2.axvspan(0.94, 1.5, color='#f0efec', zorder=0)
a2.set_ylabel('PRISM minus SOSS (ppm)')
a2.set_xlabel('wavelength (micron); shaded: PRISM columns with two usable groups; the 2.82 micron SOSS bar runs off the panel')
fig.tight_layout()
fig.savefig('prism_multi/doc/brainstorm/fig_w39_juliet.png', dpi=130)
