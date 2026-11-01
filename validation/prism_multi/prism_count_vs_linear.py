"""Observed counts against linear counts (lambda t) of the brightest pixel per column, for every
dataset with compact ramps: if the detector response depends on the accumulated count only (not
on the rate), all datasets fall on one curve.

lambda per pixel: least squares through the origin of the CRDS-linearised counts of the groups
below LOW DN (the first group alone when none is), so it rests on the nearly linear part of each
ramp; linear counts = lambda x group number (group ends; the reset offset tau ~ 0.05 group is
ignored). Median ramps of the first BLOCKS blocks of segment 1.
  python prism_count_vs_linear.py <out png> <label> [<label> ...]
Run from validation/.
"""
import sys, os, glob
from pathlib import Path
import numpy as np
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ.setdefault('CRDS_PATH', str(Path.home()/'crds_cache'))
os.environ.setdefault('CRDS_SERVER_URL', 'https://jwst-crds.stsci.edu')
import crds                                                    # noqa: E402

LOW, BLOCKS, MIN_LAST = 30000., 60, 20000.
UNCAL = 'data/wasp39_prism/jw01366004001_04101_00001-seg001_nrs1_uncal.fits'


def linearity(rows, cols):
    """CRDS linearity coefficients (k, rows, cols) for subarray rows/cols (0-based, SUB512)."""
    h = fits.getheader(UNCAL)
    ref = crds.getreferences({k: v for k, v in dict(h).items()
                              if isinstance(v, (str, int, float))},
                             reftypes=['linearity'], observatory='jwst')['linearity']
    with fits.open(ref) as f:
        r0 = h['SUBSTRT2'] - f[0].header.get('SUBSTRT2', 1)
        c0 = h['SUBSTRT1'] - f[0].header.get('SUBSTRT1', 1)
        return f['COEFFS'].data[:, r0 + rows.start:r0 + rows.stop, c0 + cols.start:c0 + cols.stop]


def main():
    out, labels = sys.argv[1], sys.argv[2:]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    coeffs = None
    for k, label in enumerate(labels):
        f = sorted(glob.glob(f'runs/prism_multi/ramps_{label}*-seg001.npz'))[0]
        d = np.load(f, allow_pickle=True)
        if coeffs is None:
            rows = slice(int(d['rows'][0]), int(d['rows'][-1]) + 1)
            cols = slice(int(d['cols'][0]), int(d['cols'][-1]) + 1)
            coeffs = linearity(rows, cols).astype(float)
        x = np.median(d['ramps'][:BLOCKS], 0).astype(float)          # groups, rows, cols
        lin = sum(c[None]*x**i for i, c in enumerate(coeffs))
        g = np.arange(1, len(x) + 1, dtype=float)[:, None, None]
        low = x < LOW
        low[0] |= ~low.any(0)                                         # first group at least
        lam = (np.where(low, lin*g, 0).sum(0)/np.where(low, g**2, 0).sum(0))
        r_best = np.argmax(x[-1], 0)
        j = np.nonzero(x[-1].max(0) > MIN_LAST)[0]
        obs = x[:, r_best[j], j]
        linear = lam[r_best[j], j][None]*g[:, 0]
        style = dict(s=3, alpha=0.35, color=f'C{k % 10}',
                     marker='o' if k < 10 else 's')
        axes[0].scatter(linear.ravel(), obs.ravel(), **style)
        axes[1].scatter(linear.ravel(), (obs/linear).ravel(), **style)
        edges = np.arange(0, 1.6e5, 2500.)
        idx = np.digitize(linear.ravel(), edges)
        med = [np.median((obs/linear).ravel()[idx == i]) if (idx == i).sum() > 5 else np.nan
               for i in range(1, len(edges))]
        axes[1].plot(edges[:-1] + 1250, med, '-', color=style['color'], lw=1.5,
                     label=f'{label} ({len(x)} groups, rate {np.median(lam[r_best[j], j]):.0f}'
                           ' DN/group)')
        print(label, len(x), 'groups;', len(j), 'columns; median rate',
              round(float(np.median(lam[r_best[j], j]))), flush=True)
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
    axes[1].set_title('ratio (lines: median per 2.5k bin)')
    axes[1].legend(fontsize=6, ncol=2)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print('saved', out)


if __name__ == '__main__':
    main()
