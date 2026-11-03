"""Do pixels differ in their non-linearity, and where? From our own ramps: for the brightest row of
every column (the core, unsaturated visits), the local slope of the ramp d ln(increment)/dx in
two charge ranges (low: below 20 kDN; high: 20-40 kDN), from groups 2 on. A pixel's deviation from
the smooth trend along the columns (running median) is compared between halves of one visit (the
noise floor), between visits (is it a property of the pixel?) and with the CRDS prediction for
the same pixel and charge (0024 and 0022).
  python prism_pixel_slope_repeat.py <out prefix> <dataset> [<dataset> ...]
Datasets by name (out-of-transit blocks, prism_share_model.OOT). Run from validation/.
"""
import sys, os, json
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ.setdefault('PRISM_DATASETS', 'all')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M                                        # noqa: E402
import prism_time_dependence as TD                                   # noqa: E402

RANGES = {'low': (3e3, 2e4), 'high': (2e4, 4e4)}
FILE_ROW = {'0024': 64, '0022': 958}               # file row of SUB512 row 0 (SUBSTRT2 959)
SMOOTH = 9                                         # columns in the running median


def slopes(x, lo, hi):
    """Mean d ln(increment)/dx (per kDN) over consecutive groups (from group 2) with the
    mid-pair counts in [lo, hi); x (groups, pixels). NaN where none."""
    inc = np.diff(np.r_[np.zeros((1,) + x.shape[1:]), x], axis=0)
    s = np.log(inc[2:]/inc[1:-1])/(0.5*(x[2:] - x[:-2]))*1e3
    mid = x[1:-1]
    use = (mid >= lo) & (mid < hi) & (inc[2:] > 0) & (inc[1:-1] > 0)
    return np.where(use.any(0), np.nansum(np.where(use, s, 0), 0)/np.maximum(use.sum(0), 1),
                    np.nan)


def crds_slope(name, rows, cols, lo, hi):
    """CRDS-predicted d ln(rate)/dx = -crds''/crds' (per kDN), mean over [lo, hi)."""
    lin = fits.getdata(M.CRDS/f'jwst_nirspec_linearity_{name}.fits', 'COEFFS').astype(float)
    c = lin[:, FILE_ROW[name] + rows, 1024 + cols]
    q = np.linspace(lo, hi, 20)[:, None]
    d1 = sum(k*c[k][None]*q**(k - 1) for k in range(1, len(c)))
    d2 = sum(k*(k - 1)*c[k][None]*q**(k - 2) for k in range(2, len(c)))
    return np.mean(-d2/d1, 0)*1e3


def deviation(v):
    """Deviation from the running median along the columns."""
    ok = np.isfinite(v)
    filled = np.where(ok, v, np.nanmedian(v))
    return np.where(ok, v - median_filter(filled, SMOOTH, mode='nearest'), np.nan)


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return (float(np.corrcoef(a[m], b[m])[0, 1]), int(m.sum())) if m.sum() > 10 else (np.nan, 0)


def main():
    prefix, datasets = sys.argv[1], sys.argv[2:]
    dev, halves = {}, {}
    core_row = None
    for t in datasets:
        x, first, mid, rows, cols, mask = TD.load(t)
        if core_row is None:
            core_row = int(np.argmax(np.median(x[:, 1] - x[:, 0], 0).sum(1)))
            rows_abs, cols_abs = int(rows[core_row]), np.asarray(cols)
            bad = mask[core_row].copy()
            for r, c in TD.HOT:
                if r == rows_abs:
                    bad |= cols_abs == c
        xs = {'all': np.median(x, 0)[:, core_row],
              'even': np.median(x[0::2], 0)[:, core_row],
              'odd': np.median(x[1::2], 0)[:, core_row]}
        del x
        sat = xs['all'][-1] > 45e3
        for rng, (lo, hi) in RANGES.items():
            for part, xx in xs.items():
                s = slopes(xx, lo, hi)
                s[bad | sat] = np.nan
                (dev if part == 'all' else halves)[(t, rng) if part == 'all'
                                                   else (t, rng, part)] = deviation(s)
        print(t, 'core row', rows_abs, 'pixels with a low/high slope',
              int(np.isfinite(dev[(t, 'low')]).sum()), int(np.isfinite(dev[(t, 'high')]).sum()),
              flush=True)
    result = {}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, rng in zip(axes, RANGES):
        lo, hi = RANGES[rng]
        crds = {name: deviation(crds_slope(name, rows_abs, cols_abs, lo, hi)) for name in FILE_ROW}
        rows_out = {}
        for t in datasets:
            rows_out[t] = dict(
                sd_dev=float(np.nanstd(dev[(t, rng)])),
                halves=corr(halves[(t, rng, 'even')], halves[(t, rng, 'odd')]),
                **{f'crds_{n}': corr(dev[(t, rng)], crds[n]) for n in FILE_ROW},
                **{f'vs_{u}': corr(dev[(t, rng)], dev[(u, rng)]) for u in datasets if u != t})
        rows_out['crds'] = dict(sd_0024=float(np.nanstd(crds['0024'])),
                                sd_0022=float(np.nanstd(crds['0022'])),
                                corr_0024_0022=corr(crds['0024'], crds['0022']))
        result[rng] = rows_out
        print(rng, json.dumps(rows_out, default=float), flush=True)
        ref = datasets[0]
        for u in datasets[1:]:
            a, b = dev[(ref, rng)], dev[(u, rng)]
            ax.plot(a, b, '.', ms=4, label=f'{u} (r = {corr(a, b)[0]:.2f})')
        a = dev[(ref, rng)]
        ax.plot(a, crds['0022'], 'kx', ms=4, label=f'CRDS 0022 (r = {corr(a, crds["0022"])[0]:.2f})')
        ax.axhline(0, color='k', lw=0.5)
        ax.axvline(0, color='k', lw=0.5)
        ax.set_xlabel(f'{ref}: pixel deviation of the ramp slope (per kDN)')
        ax.set_ylabel('same pixel, other visit / CRDS')
        ax.set_title(f'{rng} charge ({lo/1e3:.0f}-{hi/1e3:.0f} kDN), core row {rows_abs}',
                     fontsize=10)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f'{prefix}.png', dpi=110)
    json.dump(result, open(f'{prefix}.json', 'w'), indent=1, default=float)
    print('saved', prefix)


if __name__ == '__main__':
    main()
