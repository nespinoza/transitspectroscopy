"""Visit-long slopes per column (as in Alam et al. 2026), and where they come from in the ramp:
per out-of-transit block and column, the flux from (a) the first group only (raw counts, rows
summed), (b) the CRDS-linearised rate from each pixel's last group below 40k DN (as a group cut
would), (c) as (b) but from the unsaturated pixels only (no pixel of the column above 40k at the
last group in that block's median... a fixed pixel set); linear trends in ppm/hr against column,
with the columns where pixels saturate marked.
  python prism_column_trends.py <out prefix> <dataset> [<dataset> ...]
Run from validation/ (PRISM_DATASETS=bright for every dataset name).
"""
import sys, os, glob, json
from pathlib import Path
import numpy as np
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ.setdefault('PRISM_DATASETS', 'bright')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M                                        # noqa: E402
import prism_time_dependence as TD                                   # noqa: E402

CUT_DN = 40e3
STRIP0 = 895


def main():
    prefix, datasets = sys.argv[1], sys.argv[2:]
    lin = fits.getdata(M.CRDS/'jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)
    fig, axes = plt.subplots(len(datasets), 1, figsize=(12, 3.0*len(datasets)), squeeze=False)
    summary = {}
    for ax, t in zip(axes[:, 0], datasets):
        x, first, mid, rows, cols, mask = TD.load(t)
        hours = (mid - mid[0])*24.
        for r, c in TD.HOT:
            if rows[0] <= r <= rows[-1] and cols[0] <= c <= cols[-1]:
                mask[r - rows[0], c - cols[0]] = True
        keep = ~mask
        n = x.shape[1]
        # CRDS-linearised counts (SUB512 starts at full-frame row 959: strip row 64 + row)
        c = lin[:, 959 - STRIP0 + rows[0]:959 - STRIP0 + rows[-1] + 1,
                1024 + cols[0]:1024 + cols[-1] + 1]
        q = sum(c[k][None, None]*x**k for k in range(1, len(c)))
        g = np.arange(1, n + 1)[None, :, None, None]
        below = x < CUT_DN
        last = np.where(below, g, 0).max(1)                            # last group below the cut
        idx = np.clip(last - 1, 0, n - 1)
        rate = np.take_along_axis(q, idx[:, None], 1)[:, 0]/np.maximum(last, 1)
        rate = np.where(last > 0, rate, np.nan)
        sat = np.median(x[:, -1], 0) >= CUT_DN                         # saturating pixels
        f_first = (x[:, 0]*keep).sum(1)                                # blocks, cols
        f_cut = np.nansum(rate*keep, 1)
        f_unsat = np.nansum(rate*(keep & ~sat), 1)
        sat_col = sat.any(0)
        colsx = cols
        for f, name, style in ((f_first, 'first group (raw)', 'C0.'),
                               (f_cut, 'group cut (linearised, < 40k)', 'C1.'),
                               (f_unsat, 'unsaturating pixels only', 'C2.')):
            s, a, sd = TD.trend(hours, f/np.median(f, 0))
            ax.plot(colsx, 1e6*s, style, ms=3, label=name)
        ax.fill_between(colsx, -1e4, 1e4, where=sat_col, color='0.9', zorder=0,
                        label='a pixel saturates')
        s_cut = 1e6*TD.trend(hours, f_cut/np.median(f_cut, 0))[0]
        lo, hi = np.nanpercentile(s_cut, [2, 98])
        ax.set_ylim(lo - 0.3*(hi - lo), hi + 0.3*(hi - lo))
        ax.axhline(0, color='k', lw=0.5)
        white = f_cut[:, ~sat_col].sum(1)
        s_w = 1e6*TD.trend(hours, (white/np.median(white))[:, None])[0][0]
        ax.set_title(f'{t}: {hours[-1]:.1f} h, {n} groups; unsaturated-column white '
                     f'{s_w:.0f} ppm/hr', fontsize=9)
        ax.set_ylabel('trend (ppm/hr)')
        ax.grid(alpha=0.3)
        summary[t] = dict(white_unsat_cols=s_w,
                          sat_cols=1e6*float(np.nanmedian(TD.trend(
                              hours, f_cut/np.median(f_cut, 0))[0][sat_col])) if sat_col.any()
                          else None,
                          unsat_cols=1e6*float(np.nanmedian(TD.trend(
                              hours, f_cut/np.median(f_cut, 0))[0][~sat_col])))
        print(t, {k: (round(v) if v is not None else None) for k, v in summary[t].items()},
              flush=True)
    axes[0, 0].legend(fontsize=7, ncol=2)
    axes[-1, 0].set_xlabel('column')
    fig.tight_layout()
    fig.savefig(f'{prefix}.png', dpi=95)
    json.dump(summary, open(f'{prefix}.json', 'w'), indent=1)
    print('saved', prefix)


if __name__ == '__main__':
    main()
