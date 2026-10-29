"""Model-free response of the same PRISM pixels to targets of different brightness.

For each dataset (compact ramps of prism_reduce_ramps.py), the median ramp over all blocks x_k
(transit included: it moves the rate by < 2%), increments d_k = x_k - x_(k-1) (x_(-1) = 0: group 0
counted from the reset) and mid charges Q_k = (x_k + x_(k-1))/2. Each pixel's linear rate in a
dataset is r_ref(p) R_d(column): r_ref the mean of increments 1..REF_GROUPS of the faintest
dataset (Kepler-51, < 6 kDN; increment 0, from the superbias, has bias residuals of ~10-90 DN),
R_d the ratio of the column sums (rows SUM_ROWS) of the first increments per column, running
median over SMOOTH columns (sums: insensitive to sub-pixel trace shifts and to charge moved
between rows). Bad pixels (flagged in any CRDS mask, or the reference's increment 0 more than
HOT_DN off increment 1: hot, e.g. row 14 column 125) are left out of sums and figure; each
first increment is divided by 1 + CLASSICAL Q (the slope of row 15 of Kepler-51) before
summing. The trace centroid per dataset (first increments, SUM_ROWS, FIT_COLS) is printed:
shifts change the split of the linear rate between rows.
If the response depended on accumulated charge only, the gains d_k / r(p) of a pixel would fall
on one curve against Q_k for all datasets, whatever the rate. The last panel is the same
for column sums (rows SUM_ROWS, good pixels) against the row-15 mid charge of the column: it
stays at 1 where charge only moves between rows, and falls where charge is lost (classical
non-linearity, or charge leaving the rows summed).
  python prism_response_figure.py <out.png> <out.json> <tag>:<npz>[,<npz>...] ...
(the first tag is the reference.)
"""
import sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REF_GROUPS, CLASSICAL = 3, -5e-6
SUM_ROWS, SMOOTH, HOT_DN = (9, 22), 5, 500
CORE_ROWS, CORE_COLS = (13, 14, 15, 16, 17), (95, 120)
FIT_COLS = (60, 170)


def median_ramp(paths):
    """Median over every block of the segments of one dataset; rows, columns of the crop."""
    blocks = [np.load(p)['ramps'] for p in paths]
    a = np.load(paths[0])
    mask = np.any([np.load(p)['mask_dq'] != 0 for p in paths], axis=0)
    return (np.median(np.concatenate(blocks), axis=0).astype(float), a['rows'], a['cols'],
            json.loads(str(a['header'])), mask)


def main():
    out_png, out_json = sys.argv[1:3]
    data = {}
    for spec in sys.argv[3:]:
        tag, paths = spec.split(':')
        x, rows, cols, header, mask = median_ramp(paths.split(','))
        d = np.diff(np.concatenate([np.zeros((1,) + x.shape[1:]), x]), axis=0)
        q = x - d/2
        data[tag] = dict(d=d, q=q, x=x, header=header, mask=mask)
    tags = list(data)
    ref = data[tags[0]]
    r_ref = ref['d'][1:REF_GROUPS + 1].mean(axis=0)
    bad = np.any([data[t]['mask'] for t in tags], axis=0) | (np.abs(ref['d'][0] - ref['d'][1])
                                                              > HOT_DN)
    print(f'{bad.sum()} bad pixels', flush=True)
    column = np.broadcast_to(cols, r_ref.shape)
    summary = {}
    for tag in tags:
        e = data[tag]
        in_sum = ((rows >= SUM_ROWS[0]) & (rows <= SUM_ROWS[1]))[:, None] & ~bad
        fit = (cols >= FIT_COLS[0]) & (cols <= FIT_COLS[1])
        first = r_ref if tag == tags[0] else e['d'][0]/(1 + CLASSICAL*e['q'][0])
        ratio = (first*in_sum).sum(0)/(r_ref*in_sum).sum(0)
        h = SMOOTH//2
        smooth = np.array([np.median(ratio[max(0, i - h):i + h + 1]) for i in range(len(cols))])
        e['rate'] = r_ref*smooth[None]
        e['gain'] = np.where(bad, np.nan, e['d']/e['rate'])
        scatter = np.std((ratio/smooth - 1)[fit])
        profile = (first*in_sum)[:, fit]
        centroid = (rows[:, None]*profile).sum(0)/profile.sum(0)
        summary[tag] = dict(target=e['header']['TARGPROP'], ngroups=e['header']['NGROUPS'],
                            column_ratio_scatter=float(scatter),
                            centroid_row_median=float(np.median(centroid)),
                            ratio_at_col_107=float(smooth[cols == 107][0]))
        print(tag, summary[tag], flush=True)
    fig, axes = plt.subplots(len(CORE_ROWS) + 1, 1, figsize=(9, 2.6*(len(CORE_ROWS) + 1)),
                             sharex=True)
    c0, c1 = (np.searchsorted(cols, c) for c in CORE_COLS)
    colours = plt.rcParams['axes.prop_cycle'].by_key()['color']
    for ax, row in zip(axes[:-1], CORE_ROWS):
        i = int(np.searchsorted(rows, row))
        for n, tag in enumerate(tags):
            e = data[tag]
            q, g = e['q'][:, i, c0:c1], e['gain'][:, i, c0:c1]
            ax.plot(q.ravel()/1e3, g.ravel(), '.', ms=2, color=colours[n % 10], alpha=0.5,
                    label=f"{tag} ({summary[tag]['ratio_at_col_107']:.2f}x, "
                          f"{e['header']['NGROUPS']} groups)")
            ax.plot(np.median(q, axis=1)/1e3, np.median(g, axis=1), '-', color=colours[n % 10])
        ax.axhline(1, color='k', lw=0.5)
        ax.set_ylim(-0.1, 2.0)
        ax.set_ylabel(f'row {row}: d / r')
        ax.grid(alpha=0.3)
    i15 = int(np.searchsorted(rows, 15))
    in_sum = ((rows >= SUM_ROWS[0]) & (rows <= SUM_ROWS[1]))[:, None] & ~bad
    for n, tag in enumerate(tags):
        e = data[tag]
        total = ((e['d']*in_sum).sum(1)/(e['rate']*in_sum).sum(0))[:, c0:c1]
        q = e['q'][:, i15, c0:c1]
        axes[-1].plot(q.ravel()/1e3, total.ravel(), '.', ms=2, color=colours[n % 10], alpha=0.5)
        axes[-1].plot(np.median(q, axis=1)/1e3, np.median(total, axis=1), '-',
                      color=colours[n % 10])
        summary[tag]['column_sum_gain'] = np.median(total, axis=1).round(4).tolist()
        summary[tag]['row15_mid_charge'] = np.median(q, axis=1).round(0).tolist()
    axes[-1].axhline(1, color='k', lw=0.5)
    axes[-1].set_ylim(0.6, 1.1)
    axes[-1].set_ylabel(f'rows {SUM_ROWS[0]}-{SUM_ROWS[1]} sum')
    axes[-1].grid(alpha=0.3)
    axes[0].legend(fontsize=7, markerscale=4, ncol=2)
    axes[0].set_title(f'columns {CORE_COLS[0]}-{CORE_COLS[1] - 1}: increment per group over the '
                      'linear rate vs mid-group charge (dots: pixels; lines: medians)', fontsize=9)
    axes[-1].set_xlabel('mid-group charge (kDN; last panel: of row 15)')
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    json.dump(summary, open(out_json, 'w'), indent=1)


main()
