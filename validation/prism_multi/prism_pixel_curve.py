"""Recorded vs linear counts of one PRISM pixel in every dataset (compact ramps of
prism_reduce_ramps.py): is there one non-linearity curve per pixel, whatever the rate?

Median ramp over all blocks of each dataset, x_k. The linear counts of group k are r (k + 1),
r the pixel's linear rate per group (k + 1: group 0 is read one group time after the reset;
linearised WASP-39 ramps cross zero at -0.99 +- 0.01 groups). r is r_ref R_d(column) as in
prism_response_figure.py: r_ref the mean of increments 1..3 of the reference (first tag,
Kepler-51), R_d the ratio of the column sums (rows 9-22, good pixels) of the dataset's first
increments to r_ref, running median over 5 columns, each first increment divided by
1 + CLASSICAL Q. The scatter of R_d around its running median (~1-2%) is the normalisation
uncertainty of the bright datasets (shown: within +-10 columns of the pixel).
  python prism_pixel_curve.py <out.png> <row> <column> <tag>:<npz>[,<npz>...] ...
"""
import sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CLASSICAL, SUM_ROWS, SMOOTH, HOT_DN = -5e-6, (9, 22), 5, 500


def median_ramp(paths):
    """Median over every block of the segments of one dataset, CRDS-flagged pixels, metadata."""
    a = [np.load(p) for p in paths]
    x = np.median(np.concatenate([b['ramps'] for b in a]), axis=0).astype(float)
    return (x, np.any([b['mask_dq'] != 0 for b in a], axis=0), a[0]['rows'], a[0]['cols'],
            json.loads(str(a[0]['header'])))


def main():
    out_png, row, column = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    data = {}
    for spec in sys.argv[4:]:
        tag, paths = spec.split(':')
        x, mask, rows, cols, header = median_ramp(paths.split(','))
        d = np.diff(np.concatenate([np.zeros((1,) + x.shape[1:]), x]), axis=0)
        data[tag] = dict(x=x, d=d, q=x - d/2, mask=mask, header=header)
    tags = list(data)
    ref = data[tags[0]]
    r_ref = ref['d'][1:4].mean(axis=0)
    bad = (np.any([data[t]['mask'] for t in tags], axis=0)
           | (np.abs(ref['d'][0] - ref['d'][1]) > HOT_DN))
    in_sum = ((rows >= SUM_ROWS[0]) & (rows <= SUM_ROWS[1]))[:, None] & ~bad
    i, j = int(np.searchsorted(rows, row)), int(np.searchsorted(cols, column))
    h = SMOOTH//2
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for tag in tags:
        e = data[tag]
        first = r_ref if tag == tags[0] else e['d'][0]/(1 + CLASSICAL*e['q'][0])
        ratio = (first*in_sum).sum(0)/(r_ref*in_sum).sum(0)
        running = np.array([np.median(ratio[max(0, c - h):c + h + 1])
                            for c in range(len(cols))])
        smooth = running[j]
        scatter = np.std((ratio/running)[max(0, j - 10):j + 11][~bad[i, max(0, j - 10):j + 11]]
                         - 1)
        rate = r_ref[i, j]*smooth
        groups = np.arange(1, e['x'].shape[0] + 1)
        linear = rate*groups
        recorded = e['x'][:, i, j]
        label = (f"{tag}: {e['header']['NGROUPS']} groups, {rate:,.0f} DN/group "
                 f"(normalisation +-{100*scatter:.1f}%)")
        line, = axes[0].plot(linear/1e3, recorded/1e3, 'o-', ms=4, label=label)
        axes[1].errorbar(linear/1e3, recorded/linear, yerr=scatter*recorded/linear, fmt='o-',
                         ms=4, color=line.get_color(), capsize=2)
        print(tag, 'rate', round(rate), 'recorded/linear',
              np.round(recorded/linear, 4).tolist(), flush=True)
    top = max(axes[0].get_xlim()[1], 60)
    axes[0].plot([0, top], [0, top], 'k:', lw=0.8, label='linear')
    axes[0].set_xlim(0, top)
    axes[0].set_ylim(0, 62)
    axes[0].set_xlabel('linear counts: rate x time since reset (kDN)')
    axes[0].set_ylabel('recorded counts (kDN)')
    axes[0].legend(fontsize=7)
    axes[1].axhline(1, color='k', lw=0.5)
    axes[1].set_xlim(0, top)
    axes[1].set_ylim(0, 1.1)
    axes[1].set_xlabel('linear counts (kDN)')
    axes[1].set_ylabel('recorded / linear')
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(f'NIRSpec PRISM SUB512 NRS1, pixel row {row} column {column}: median ramps '
                 'of each dataset', fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)


main()
