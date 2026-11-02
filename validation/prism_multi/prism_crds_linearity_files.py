"""Which CRDS linearity straightens long SUB512 ramps (WD 0145, Kepler-51)? Per pixel: linearise
the median ramp with the SUB512 (window-mode) file 0024 or the full-frame file 0022 (slope term
removed), drop the first 2 groups, fit a line (slope + intercept), report residual/counts; plot
both corrections on the fit window and the residual bow of each.
  python prism_crds_linearity_files.py <out png>
Run from validation/.
"""
import sys, glob, json
from pathlib import Path
import numpy as np
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REFS = Path.home()/'crds_cache/references/jwst/nirspec'
STRIP0 = 895                    # first row (1-based) of the SUB512 file 0024
LABELS = ('wd0145', 'kepler51')
FILES = (('none', '0.5'), ('SUB512 file 0024', 'C0'), ('full-frame 0022', 'C3'))


def linearise(c, y):
    """CRDS polynomial without the constant, divided by the slope term."""
    return sum(c[k]*y**k for k in range(1, len(c)))/c[1]


def bow(label, coeffs):
    """Linearised ramp minus a straight line (groups 3 on), per pixel ending at 15-50 kDN."""
    d = np.load(sorted(glob.glob(f'runs/prism_multi/ramps_{label}*-seg001.npz'))[0],
                allow_pickle=True)
    hdr = d['header'].item() if d['header'].dtype == object else json.loads(str(d['header']))
    rr = int(hdr['SUBSTRT2']) - STRIP0 + np.asarray(d['rows'])
    cc = int(hdr['SUBSTRT1']) - 1 + np.asarray(d['cols'])
    x = np.median(d['ramps'], 0).astype(float)                       # groups, rows, cols
    n = len(x)
    t = np.arange(3, n + 1, dtype=float)
    A = np.stack([t, np.ones_like(t)], 1)
    out = {}
    for name, C in coeffs.items():
        res = []
        for i, j in zip(*np.nonzero((x[-1] > 15e3) & (x[-1] < 50e3))):
            y = x[:, i, j] if C is None else linearise(C[:, rr[i], cc[j]], x[:, i, j])
            line = A @ np.linalg.lstsq(A, y[2:], rcond=None)[0]
            res.append((y[2:] - line)/line)
        out[name] = np.array(res)
        rms = np.sqrt(np.mean(out[name]**2))
        print(f'{label:9s} {name:17s} {len(res)} pixels: rms {rms*1e3:5.2f}e-3, '
              f'median end {np.median(out[name][:, -1])*1e3:6.2f}e-3', flush=True)
    return t, out


def main():
    out = sys.argv[1]
    sub = fits.getdata(REFS/'jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)
    full = fits.getdata(REFS/'jwst_nirspec_linearity_0022.fits', 'COEFFS').astype(float)
    full = full[:, STRIP0 - 1:STRIP0 - 1 + sub.shape[1]]
    coeffs = dict(zip([f for f, _ in FILES], (None, sub, full)))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    xq = np.linspace(1e3, 55e3, 100)
    rows, cols = slice(64 + 10, 64 + 22), slice(1124, 1137)     # SUB512 rows 10-21, 100-112
    for (name, color), C in zip(FILES[1:], (sub, full)):
        c = C[:, rows, cols].reshape(len(C), -1, 1)
        k = linearise(c, xq[None])/xq[None]
        axes[0].fill_between(xq, *np.percentile(k, [5, 95], 0), color=color, alpha=0.3)
        axes[0].plot(xq, np.median(k, 0), color=color, label=name)
    axes[0].set_xlabel('observed counts (DN)')
    axes[0].set_ylabel('linearised / observed (slope term removed)')
    axes[0].set_title('CRDS correction, rows 10-21, columns 100-112 (median, 5-95%)', fontsize=10)
    axes[0].legend(fontsize=8)
    for ax, label in zip(axes[1:], LABELS):
        t, res = bow(label, coeffs)
        for name, color in FILES:
            r = res[name]*1e3
            ax.plot(t, np.median(r, 0), '-o', ms=3, color=color, label=name)
            ax.fill_between(t, *np.percentile(r, [25, 75], 0), color=color, alpha=0.15)
        ax.axhline(0, color='k', lw=0.5)
        ax.set_xlabel('group')
        ax.set_ylabel('linearised ramp - straight line (1e-3 of counts)')
        ax.set_title(f'{label}: pixels ending at 15-50k DN (median, 25-75%)', fontsize=10)
        ax.legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print('saved', out)


if __name__ == '__main__':
    main()
