"""White light curves from compact ramps (first group summed over the region, per block of
integrations), to pick the out-of-transit ranges of new datasets.
  python prism_white_lc.py <out png> <label> [<label> ...]
Run from validation/.
"""
import sys, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    out, labels = sys.argv[1], sys.argv[2:]
    fig, axes = plt.subplots(len(labels), 1, figsize=(11, 2.4*len(labels)), squeeze=False)
    for ax, label in zip(axes[:, 0], labels):
        flux, first = [], []
        for f in sorted(glob.glob(f'runs/prism_multi/ramps_{label}_*-seg*.npz')):
            d = np.load(f, allow_pickle=True)
            flux.append(d['ramps'][:, 0].astype(float).sum((1, 2)))
            first.append(d['first_int'] + int(d['block'])/2)
        flux, first = np.concatenate(flux), np.concatenate(first)
        flux /= np.median(flux)
        ax.plot(first, flux, '.', ms=2)
        lo, hi = np.percentile(flux, [1, 99])
        ax.set_ylim(lo - 0.3*(hi - lo), hi + 0.3*(hi - lo))
        ax.set_title(f'{label}: {len(first)} blocks, last integration {first[-1]:.0f}',
                     fontsize=9)
        ax.grid(alpha=0.3)
        print(label, 'blocks', len(first), 'last int', int(first[-1]), flush=True)
    axes[-1, 0].set_xlabel('integration')
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    print('saved', out)


if __name__ == '__main__':
    main()
