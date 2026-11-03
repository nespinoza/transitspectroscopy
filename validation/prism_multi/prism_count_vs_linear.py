"""Observed counts against linear counts (lambda t) of the brightest pixel per column, for every
dataset with compact ramps: if the detector response depends on the accumulated count only (not
on the rate), all datasets fall on one curve.

lambda per pixel: least squares through the origin of the CRDS-linearised counts of the groups
below LOW DN (the first group alone when none is), so it rests on the nearly linear part of each
ramp; linear counts = lambda x group number (group ends; the reset offset tau ~ 0.05 group is
ignored). Median ramps of the first BLOCKS blocks of segment 1.
  python prism_count_vs_linear.py <out png> <dataset> [<dataset> ...]   (all: every fit dataset)
Run from validation/.
"""
import sys, os, glob
from pathlib import Path
import numpy as np
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ.setdefault('PRISM_DATASETS', 'all')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M                                        # noqa: E402
import prism_time_dependence as TD                                   # noqa: E402

LOW, BLOCKS, MIN_LAST = 30000., 60, 20000.
BAD = {(14, 125)}                                         # (row, column): hot since 2023
HIGHLIGHT = ('wd0145', 'kepler51')                # long ramps (33, 17 groups): drawn underneath
COLORS = [c for i, c in enumerate(plt.get_cmap('tab20').colors) if i not in (14, 15)] + [
    'k', 'tab:olive']                                     # no greys (they read as background)


def linearity(rows, cols):
    """CRDS SUB512 linearity (0024) coefficients (k, rows, cols) for subarray rows/cols
    (0-based): its strip starts 64 rows below SUB512 and at full-frame column 1024."""
    lin = fits.getdata(M.CRDS/'jwst_nirspec_linearity_0024.fits', 'COEFFS')
    return lin[:, 64 + rows.start:64 + rows.stop, 1024 + cols.start:1024 + cols.stop]


def main():
    out, labels = sys.argv[1], sys.argv[2:]
    if labels == ['all']:
        labels = list(M.DATASETS)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    coeffs = None
    legend = dict(spill=False, hot=False, other=False)
    for k, label in enumerate(labels):
        ramps, _, _, rows_d, cols_d, _ = TD.load(label)
        d = dict(rows=rows_d, cols=cols_d)
        if coeffs is None:
            rows = slice(int(d['rows'][0]), int(d['rows'][-1]) + 1)
            cols = slice(int(d['cols'][0]), int(d['cols'][-1]) + 1)
            coeffs = linearity(rows, cols).astype(float)
        x = np.median(ramps[:BLOCKS], 0).astype(float)                # groups, rows, cols
        del ramps
        lin = sum(c[None]*x**i for i, c in enumerate(coeffs))
        g = np.arange(1, len(x) + 1, dtype=float)[:, None, None]
        low = x < LOW
        low[0] |= ~low.any(0)                                         # first group at least
        lam = (np.where(low, lin*g, 0).sum(0)/np.where(low, g**2, 0).sum(0))
        r_best = np.argmax(x[-1], 0)
        j = np.nonzero(x[-1].max(0) > MIN_LAST)[0]
        obs = x[:, r_best[j], j]
        linear = lam[r_best[j], j][None]*g[:, 0]
        rows_abs = np.asarray(d['rows'])[r_best[j]]
        cols_abs = np.asarray(d['cols'])[j]
        hot = np.array([(r, c) in BAD for r, c in zip(rows_abs, cols_abs)])
        spill = (r_best[j] != np.argmax(x[0], 0)[j]) & ~hot       # not the brightest in light
        normal = ~hot & ~spill
        color = COLORS[k % len(COLORS)]                             # every dataset its colour
        style = dict(s=4, alpha=0.7, color=color, zorder=1 if label in HIGHLIGHT else 3)
        name = f'{label} ({len(x)} groups, {np.median(lam[r_best[j], j]):.0f} DN/group)'
        for ax, y in ((axes[0], obs), (axes[1], obs/linear)):
            ax.scatter(linear[:, normal].ravel(), y[:, normal].ravel(), label=name, **style)
            ax.scatter(linear[:, spill].ravel(), y[:, spill].ravel(), marker='^', s=10,
                       color='tab:purple', alpha=0.6, zorder=2,
                       label='neighbour of a full core (spill in)' if not legend['spill']
                       and spill.any() else None)
            ax.scatter(linear[:, hot].ravel(), y[:, hot].ravel(), marker='X', s=40,
                       color='red', edgecolor='k', zorder=4,
                       label='hot pixel row 14, column 125' if not legend['hot']
                       and hot.any() else None)
        legend['spill'] |= bool(spill.any())
        legend['hot'] |= bool(hot.any())
        edges = np.arange(0, 1.6e5, 2500.)
        r = (obs/linear)[:, normal].ravel()
        idx = np.digitize(linear[:, normal].ravel(), edges)
        med = [np.median(r[idx == i]) if (idx == i).sum() > 5 else np.nan
               for i in range(1, len(edges))]
        axes[1].plot(edges[:-1] + 1250, med, '-', color=color, lw=1.5, zorder=5)
        print(label, len(x), 'groups;', len(j), 'columns; hot', int(hot.sum()), 'spill',
              int(spill.sum()), flush=True)
    m = np.linspace(0, 1.5e5, 10)
    axes[0].plot(m, m, 'k:', lw=0.8)
    axes[0].axhline(55400, color='k', lw=0.5)
    axes[0].set_xlim(0, 1.5e5)
    axes[0].set_ylim(0, 6.2e4)
    axes[0].set_xlabel('linear counts lambda t (DN)')
    axes[0].set_ylabel('observed counts (DN)')
    axes[0].set_title('brightest pixel per column, all groups')
    axes[1].set_xlim(0, 7.5e4)
    axes[1].set_ylim(0.7, 1.05)
    axes[1].axhline(1, color='k', lw=0.5)
    axes[1].set_xlabel('linear counts lambda t (DN)')
    axes[1].set_ylabel('observed / linear')
    axes[1].set_title('ratio (lines: median per 2.5k bin, normal pixels)')
    axes[0].legend(fontsize=7, loc='lower right', ncol=2, markerscale=2)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print('saved', out)


if __name__ == '__main__':
    main()
