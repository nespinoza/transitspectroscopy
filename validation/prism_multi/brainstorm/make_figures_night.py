"""Figures of the overnight experiments. Writes prism_multi/doc/brainstorm/fig_n_*.png. Run from
validation/ after the e*.py scripts."""

import re, sys, json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, 'prism_multi')
sys.path.insert(0, 'prism_multi/brainstorm')
import soss_fine as S

B = Path('runs/prism_multi/brainstorm')
OUT = Path('prism_multi/doc/brainstorm')
BLUE, ORANGE, AQUA, YELLOW = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'
INK, INK2, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update(
    {
        'figure.facecolor': SURFACE,
        'axes.facecolor': SURFACE,
        'savefig.facecolor': SURFACE,
        'font.size': 12,
        'axes.edgecolor': INK2,
        'axes.labelcolor': INK,
        'text.color': INK,
        'xtick.color': INK2,
        'ytick.color': INK2,
        'axes.grid': True,
        'grid.color': GRID,
        'grid.linewidth': 0.8,
        'axes.axisbelow': True,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'lines.linewidth': 2,
        'legend.frameon': False,
        'axes.titlesize': 13,
        'axes.titlelocation': 'left',
    }
)


def fig_wasp39():
    fine = np.load(S.OUT)['fine']
    r = np.load(B / 'e1m_lt50.npz')
    t = S.truth_for_bins(r['edges'], r['wl'], np.median(r['flux'], axis=0), 2.0, fine)
    c = 0.5 * (r['edges'][:-1] + r['edges'][1:])
    pipe = np.load('wasp39/results/prism_spectrum_trunccrds_best_ld.npz')
    n = min(len(pipe['depth']), len(t))
    m = (c > 0.62) & (c < 2.8)
    m[n:] = False
    d = r['depth'] / r['kappa']
    level = np.nanmedian(1e6 * (d - t[:, 0])[m])
    level_p = np.nanmedian(1e6 * (pipe['depth'][:n] - t[:n, 0])[m[:n]])
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)
    ax = axes[0]
    ax.axhline(0, color=INK2, lw=1)
    ax.axvspan(0.68, 1.9, color='#f0efec', zorder=0)
    ax.plot(
        c[:n][m[:n]],
        1e6 * (pipe['depth'][:n] - t[:n, 0])[m[:n]] - level_p,
        color=ORANGE,
        marker='o',
        ms=7,
        label='Pipeline group cut (slopes only)',
    )
    ax.plot(
        c[m],
        1e6 * (d - t[:, 0])[m] - level,
        color=BLUE,
        marker='o',
        ms=7,
        label='Linearised column sum, reset as zero point',
    )
    ax.set_ylabel('depth minus SOSS (ppm)')
    ax.set_title(
        'WASP-39 b, 0.04 micron bins; shaded: saturated range. Each curve has its median removed'
    )
    ax.legend(loc='lower right')
    ax = axes[1]
    for name, dep, col in (
        ('Pipeline group cut', pipe['depth'][:n], ORANGE),
        ('Linearised column sum', d[:n], BLUE),
    ):
        k = np.nonzero((c[:n] > 0.62) & (c[:n] < 2.8) & np.isfinite(dep) & np.isfinite(t[:n, 0]))[0]
        nb = len(k) // 5
        x, y = [], []
        for i in range(nb):
            j = k[i * 5 : (i + 1) * 5]
            x.append(c[j].mean())
            y.append(1e6 * np.mean(dep[j] - t[j, 0]))
        y = np.array(y)
        ax.plot(x, y - np.median(y), color=col, marker='o', ms=8, label=name)
    ax.axhline(0, color=INK2, lw=1)
    ax.axvspan(0.68, 1.9, color='#f0efec', zorder=0)
    ax.set_xlabel('wavelength (micron)')
    ax.set_ylabel('depth minus SOSS (ppm)')
    ax.set_title('The same in 0.2 micron bins')
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_n_wasp39.png', dpi=130)
    plt.close(fig)


def fig_pg1057():
    d = {}
    block = None
    for line in open(B / 'logs/e10_onelaw.log'):
        if line.startswith('best fit'):
            block = 'best'
        elif line.startswith('hand estimate'):
            block = None
        m = re.match(r'\s+(data|model)?\s*(own|\+-1|\+-2)\s+(.*)', line)
        if m and block:
            if m.group(1):
                who = m.group(1)
            vals = np.array([float(x) if x != 'nan' else np.nan for x in m.group(3).split()])
            d[(who, m.group(2))] = vals
    xb = np.arange(36, 57, 2) + 1
    fig, ax = plt.subplots(figsize=(10, 5))
    for key, col, label in (
        ('own', BLUE, 'The filling pixel'),
        ('+-1', ORANGE, 'Gain in rows +-1'),
        ('+-2', AQUA, 'Gain in rows +-2'),
    ):
        ax.plot(xb[:10], d[('data', key)][:10], color=col, marker='o', ms=8, label=f'{label}, data')
        ax.plot(xb[:10], d[('model', key)][:10], color=col, ls=(0, (3, 2)), label=f'{label}, model')
    ax.set_xlabel('recorded counts of the filling pixel (kDN)')
    ax.set_ylabel('linearised rate / light of the filling pixel')
    ax.set_title('PG 1057+719, hand-off at about 0.5 kDN per group; one law with four numbers')
    ax.legend(loc='center left', fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_n_pg1057.png', dpi=130)
    plt.close(fig)


def fig_trappist():
    r = np.load(B / 'e2_events.npz')
    meta = json.loads(str(r['meta']))
    specs, errs = r['specs'], r['errs']
    c = 0.5 * (r['edges'][:-1] + r['edges'][1:])
    names = [('b', 'TRAPPIST-1 b'), ('e', 'TRAPPIST-1 e'), ('d', 'TRAPPIST-1 d')]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.4), sharex=True)
    for ax, (pl, title) in zip(axes, names):
        k = [i for i, m in enumerate(meta) if m['guess'] == pl]
        d, e = specs[k], errs[k]
        lev = np.array([np.nansum(x / y**2) / np.nansum(1 / y**2) for x, y in zip(d, e)])[:, None]
        for row in d - lev:
            ax.plot(c, 1e6 * row, color='#c9c8c3', lw=1)
        w = 1 / e**2
        mean = np.nansum((d - lev) * w, axis=0) / np.nansum(w, axis=0)
        err = 1 / np.sqrt(np.nansum(w, axis=0))
        ax.errorbar(
            c,
            1e6 * mean,
            1e6 * err,
            color=BLUE,
            marker='o',
            ms=6,
            lw=2,
            label=f'Weighted mean of {len(k)} transits',
        )
        ax.axvspan(1.0, 1.32, color='#f0efec', zorder=0)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_ylim(-700, 700)
        ax.set_ylabel('depth minus level (ppm)')
        ax.set_title(f'{title} (grey: each transit)')
        ax.legend(loc='upper right')
    axes[-1].set_xlabel('wavelength (micron); shaded: the band where the core fills')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_n_trappist.png', dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    fig_wasp39()
    fig_pg1057()
    if (B / 'e2_events.npz').exists():
        fig_trappist()
