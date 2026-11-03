"""Do the per-pixel offsets drift during a TSO? Per block of integrations and pixel: a line through
groups 2..N; its intercept at group 0 (the offset) and the first-group excess x1 - line(1) (the
reset deficit), medians over pixels in count classes (faint pixels: non-linearity negligible), as a
function of integration, with the transit and the out-of-transit ranges of the fit marked.
  python prism_offset_vs_time.py <label> <out png> [first in-transit int] [last]
Run from validation/.
"""
import sys, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CLASSES = ((0, 2e3, 'last group < 2k DN (faint)'), (2e3, 1e4, '2-10k DN'),
           (1e4, 3e4, '10-30k DN (unsaturated bright)'))


def main():
    label, out = sys.argv[1:3]
    t_in = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else None
    ramps, first = [], []
    for f in sorted(glob.glob(f'runs/prism_multi/ramps_{label}_*-seg*.npz')):
        d = np.load(f, allow_pickle=True)
        ramps.append(d['ramps'].astype(float))
        first.append(d['first_int'])
        mask = d['mask_dq'] != 0
    x = np.concatenate(ramps)                                         # blocks, groups, rows, cols
    first = np.concatenate(first)
    n = x.shape[1]
    g = np.arange(2, n + 1, dtype=float)
    gm = g.mean()
    slope = ((x[:, 1:] - x[:, 1:].mean(1, keepdims=True))*(g - gm)[None, :, None, None]).sum(1)
    slope /= ((g - gm)**2).sum()
    icpt = x[:, 1:].mean(1) - slope*gm
    excess = x[:, 0] - (icpt + slope)
    level = np.median(x[:, -1], 0)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for k, (lo, hi, name) in enumerate(CLASSES):
        m = (level >= lo) & (level < hi) & ~mask
        for ax, q in zip(axes, (icpt, excess)):
            y = np.median(q[:, m], 1)
            ax.plot(first, y - np.median(y), '.', ms=3, color=f'C{k}',
                    label=f'{name}: {m.sum()} px, median {np.median(y):.1f} DN')
        print(name, int(m.sum()), 'px; intercept median', round(float(np.median(icpt[:, m])), 2),
              'excess median', round(float(np.median(excess[:, m])), 2), flush=True)
        if t_in:
            inside = (first >= t_in[0]) & (first < t_in[1])
            for qn, q in (('intercept', icpt), ('first-group excess', excess)):
                y = np.median(q[:, m], 1)
                print(f'   {qn}: in - out {np.median(y[inside]) - np.median(y[~inside]):+.2f} DN '
                      f'(block scatter {1.4826*np.median(np.abs(y - np.median(y))):.2f})',
                      flush=True)
    for ax, name in zip(axes, ('intercept at group 0 (offset)', 'first-group excess over line')):
        if t_in:
            ax.axvspan(*t_in, color='0.85', zorder=0, label='flat-bottom transit (fit window)')
        ax.set_ylabel(f'{name} - median (DN)')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axes[1].set_xlabel('integration')
    axes[0].set_title(f'{label}: per-pixel offsets through the visit (blocks of integrations)',
                      fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print('saved', out)


if __name__ == '__main__':
    main()
