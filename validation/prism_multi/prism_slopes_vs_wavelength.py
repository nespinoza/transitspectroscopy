"""Visit-long slopes against wavelength for every TSO (as in Alam et al. 2026), split by whether
the visit saturates: out-of-transit blocks, flux per 0.1 um bin from each pixel's CRDS-linearised
last group below 40k DN (a group cut), linear trend in ppm/hr. Saturating visits are compared
with visits that never reach 45k DN, and the wavelengths where pixels saturate are marked.
  python prism_slopes_vs_wavelength.py <out prefix>
Run from validation/.
"""
import sys, os, json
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

EDGES = np.round(np.arange(0.6, 4.41, 0.1), 2)
SKIP = ('wasp19a', 'ph2b')        # pointing drift (above/below split), 2.3 h only


def main():
    prefix = sys.argv[1]
    spec = np.load(M.RUNS/'prism/spec_trunccrds_seg001.npz')
    wlmap = dict(zip(spec['x'], spec['wavelengths']))
    lin = fits.getdata(M.CRDS/'jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)
    res = {}
    for t in M.OOT:
        if t in SKIP:
            continue
        x, first, mid, rows, cols, mask = TD.load(t)
        hours = (mid - mid[0])*24.
        if hours[-1] < 3:
            continue
        c = lin[:, 64 + rows[0]:64 + rows[-1] + 1, 1024 + cols[0]:1024 + cols[-1] + 1]
        n = x.shape[1]
        q = sum(c[k][None, None]*x**k for k in range(1, len(c)))
        g = np.arange(1, n + 1)[None, :, None, None]
        last = np.where(x < 40e3, g, 0).max(1)
        idx = np.clip(last - 1, 0, n - 1)
        rate = np.take_along_axis(q, idx[:, None], 1)[:, 0]/np.maximum(last, 1)
        rate = np.where(last > 0, rate, np.nan)*~mask
        wl = np.array([wlmap.get(cc, np.nan) for cc in cols])
        peak = np.median(x[:, -1], 0)
        slope, satb = [], []
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
            j = (wl >= lo) & (wl < hi)
            if not j.any():
                slope.append(np.nan)
                satb.append(False)
                continue
            f = np.nansum(rate[:, :, j], (1, 2))
            slope.append(1e6*TD.trend(hours, (f/np.median(f))[:, None])[0][0])
            satb.append(bool((peak[:, j] > 45e3).any()))
        res[t] = dict(slope=slope, sat=satb, saturating=bool(peak.max() > 45e3),
                      hours=float(hours[-1]))
        print(t, 'saturating' if res[t]['saturating'] else 'not saturating', flush=True)
    wc = 0.5*(EDGES[1:] + EDGES[:-1])
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for t, r in res.items():
        y = np.array(r['slope'])
        ax = axes[0] if r['saturating'] else axes[1]
        ax.plot(wc, y, '-', lw=0.8, alpha=0.7, label=t)
        s = np.array(r['sat'])
        ax.plot(wc[s], y[s], 'o', ms=3, color=ax.lines[-1].get_color())
    for ax, title in zip(axes, ('saturating visits (dots: bins where pixels saturate)',
                                'visits that never reach 45k DN')):
        med = np.nanmedian([np.array(r['slope']) for r in res.values()
                            if r['saturating'] == (ax is axes[0])], 0)
        ax.plot(wc, med, 'k-', lw=2.5, label='median')
        ax.axhline(0, color='k', lw=0.5)
        ax.set_ylim(-1200, 600)
        ax.set_ylabel('visit-long slope (ppm/hr)')
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6, ncol=4)
    axes[1].set_xlabel('wavelength (um)')
    fig.tight_layout()
    fig.savefig(f'{prefix}.png', dpi=110)
    json.dump(dict(edges=EDGES.tolist(), results=res), open(f'{prefix}.json', 'w'), indent=1)
    print('saved', prefix)


if __name__ == '__main__':
    main()
