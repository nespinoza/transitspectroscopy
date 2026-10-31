"""Before / after: WASP-39 b flat-bottom depths per column and per bin from the light curves of
two model corrections (prism_share_lightcurves.py outputs), against the group cut and SOSS.
  python prism_share_compare.py <out png> <label 1> <lc prefix 1> <label 2> <lc prefix 2> ...
Run from validation/.
"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M                                        # noqa: E402
from prism_share_lightcurves import clipped_mean                     # noqa: E402


def main():
    out = sys.argv[1]
    runs = list(zip(sys.argv[2::2], sys.argv[3::2]))
    P = M.prepare('runs/prism_multi', (100, 113))
    rows = slice(10 - P['r0'], 21 - P['r0'])
    w_use = P['use'][rows]
    li, lo = P['lam_cut']['wasp39_in'][rows], P['lam_cut']['wasp39_out'][rows]
    cut_col = 1e6*(1 - np.where(w_use, li, 0).sum(0)/np.where(w_use, lo, 0).sum(0))[1:-1]
    columns = P['c0'] + 1 + np.arange(len(cut_col))
    fig, axes = plt.subplots(2, 1, figsize=(8, 8))
    axes[0].plot(columns, cut_col, 'ks-', mfc='none', label='group cut')
    first = None
    for k, (label, prefix) in enumerate(runs):
        c = np.load(f'{prefix}_curves.npz')
        i = c['integration']
        oot = np.any([(i >= a) & (i < b) for a, b in M.OOT['wasp39'][1]], 0)
        flat = np.any([(i >= a) & (i < b) for a, b in M.IN_TRANSIT[1]], 0)
        r = c['corrected'][:, 1:-1]
        d = np.array([1 - clipped_mean(r[flat, j])[0]/clipped_mean(r[oot, j])[0]
                      for j in range(r.shape[1])])*1e6
        rms = np.sqrt(np.mean((d - cut_col)**2))
        axes[0].plot(columns + 0.1*(k - 0.5), d, 'o-', color=f'C{k}',
                     label=f'{label}: rms vs cut {rms:.0f} ppm')
        table = json.load(open(f'{prefix}.json'))['table']
        x = np.array([row['bin'] for row in table]) + 0.02
        if first is None:
            first = table
            axes[1].plot(x, [row['soss_flat'] for row in table], 'k-',
                         label='SOSS (flat-bottom equivalent)')
            axes[1].plot(x, [row['cut'] for row in table], 'ks', mfc='none', label='group cut')
        s = json.load(open(f'{prefix}.json'))['summary']['corrected_minus_cut']
        axes[1].errorbar(x + 0.004*(k - 0.5), [row['corrected'] for row in table],
                         [row['corrected_err'] for row in table], fmt='o', color=f'C{k}',
                         label=f"{label}: - cut {s['mean']:+.0f}, rms {s['rms']:.0f} ppm")
        print(label, 'per column', d.round(0).tolist(), f'rms vs cut {rms:.0f}')
    axes[0].set_xlabel('column')
    axes[0].set_ylabel('flat-bottom depth (ppm)')
    axes[1].set_xlabel('wavelength (micron)')
    axes[1].set_ylabel('flat-bottom depth (ppm)')
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print('saved', out)


if __name__ == '__main__':
    main()
