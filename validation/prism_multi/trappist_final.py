"""TRAPPIST-1 spectra per planet: transits weighted by their total error (white noise plus the slow noise
measured with fake transits in the same visit). Repeatability, saturated band against its neighbours, a
figure. Run from validation/ after prism_trappist.py spectra.
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_trappist as T  # noqa: E402

OUT = T.OUT
d = np.load(OUT / 'spectra.npz')
meta = json.loads(str(d['meta']))
dep, err, slow, edges = d['dep'], d['err'], d['slow'], d['edges']
c = 0.5 * (edges[:-1] + edges[1:])
tot = np.hypot(err, slow)
keep = np.array([m['planet'] != '?' and m['rms'] < T.MAX_RMS for m in meta])
sat = (c > 1.0) & (c < 1.32)
nbr = ((c > 0.76) & (c < 1.0)) | ((c > 1.32) & (c < 1.64))
ctrl = (c > 1.64) & (c < 3.0)
good = np.isfinite(dep) & np.isfinite(tot)
res = {}
print(
    'planet, transits, white level (ppm), repeatability chi2/dof with white-noise errors and '
        'with total errors; '
    'error of the mean per bin (saturated band, elsewhere); saturated band minus neighbours '
        'and minus control'
)
for pl in T.EXPECT:
    idx = np.nonzero([keep[i] and meta[i]['planet'] == pl for i in range(len(meta))])[0]
    if not len(idx):
        continue
    w = np.where(good[idx], 1 / tot[idx] ** 2, 0.0)
    D = np.where(good[idx], dep[idx], 0.0)
    lev = (D * w).sum(1) / w.sum(1)
    dd = D - lev[:, None]
    mean = (dd * w).sum(0) / np.maximum(w.sum(0), 1e-30)
    er = 1 / np.sqrt(np.maximum(w.sum(0), 1e-30))
    r = (dd - mean) * good[idx]
    dof = max(good[idx].sum() - good[idx].any(0).sum() - len(idx), 1)
    chi_w = np.sum((r / np.where(good[idx], err[idx], 1.0)) ** 2) / dof
    chi_t = np.sum((r / np.where(good[idx], tot[idx], 1.0)) ** 2) / dof
    wm = 1 / er**2
    avg = lambda m: (np.sum(mean[m] * wm[m]) / np.sum(wm[m]), 1 / np.sqrt(np.sum(wm[m])))
    a_s, e_s = avg(sat)
    a_n, e_n = avg(nbr)
    a_c, e_c = avg(ctrl)
    res[pl] = dict(
        c=c,
        mean=mean
        + np.sum(lev / np.median(tot[idx], axis=1) ** 2)
        / np.sum(1 / np.median(tot[idx], axis=1) ** 2),
        rel=mean,
        err=er,
        n=len(idx),
    )
    print(
        f'  {pl}: {len(idx):2d}, level {1e6 * lev.mean():5.0f} (rms {1e6 * lev.std():3.0f}), '
            f'chi2/dof {chi_w:5.2f} -> {chi_t:4.2f}; error {1e6 * np.median(er[sat]):3.0f}, '
                f'{1e6 * np.median(er[~sat & (c > 0.76)]):3.0f}; '
        f'sat-nbr {1e6 * (a_s - a_n):+5.0f} +- {1e6 * np.hypot(e_s, e_n):3.0f}; sat-ctrl '
            f'{1e6 * (a_s - a_c):+5.0f} +- {1e6 * np.hypot(e_s, e_c):3.0f}',
        flush=True,
    )
np.savez(
    OUT / 'final_stacks.npz',
    **{f'{k}_rel': v['rel'] for k, v in res.items()},
    **{f'{k}_err': v['err'] for k, v in res.items()},
    c=c,
)
BLUE, INK2, GRID, SURFACE = '#2a78d6', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update(
    {
        'figure.facecolor': SURFACE,
        'axes.facecolor': SURFACE,
        'savefig.facecolor': SURFACE,
        'font.size': 12,
        'axes.edgecolor': INK2,
        'xtick.color': INK2,
        'ytick.color': INK2,
        'axes.grid': True,
        'grid.color': GRID,
        'axes.axisbelow': True,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'legend.frameon': False,
        'axes.titlesize': 13,
        'axes.titlelocation': 'left',
    }
)
names = [p for p in ('b', 'e', 'd') if p in res]
fig, axes = plt.subplots(len(names), 1, figsize=(11, 2.8 * len(names)), sharex=True)
for ax, pl in zip(np.atleast_1d(axes), names):
    idx = np.nonzero([keep[i] and meta[i]['planet'] == pl for i in range(len(meta))])[0]
    m_ = c > 0.72
    ax.errorbar(
        c[m_],
        1e6 * res[pl]['rel'][m_],
        1e6 * res[pl]['err'][m_],
        color=BLUE,
        marker='o',
        ms=5,
        lw=1.5,
    )
    ax.axvspan(1.0, 1.32, color='#f0efec', zorder=0)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_ylim(-500, 500)
    ax.set_ylabel('ppm')
    ax.set_title(
        f'TRAPPIST-1 {pl}: {res[pl]["n"]} transits, depth minus its level, 0.08 micron bins'
    )
np.atleast_1d(axes)[-1].set_xlabel('wavelength (micron); shaded: the band where the core fills')
fig.tight_layout()
fig.savefig('prism_multi/doc/brainstorm/fig_t1_spectra.png', dpi=130)
