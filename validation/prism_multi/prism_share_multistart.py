"""Summary of the multi-start fits of the reduced problem (prism_share_reduced.py): solutions ranked
by chi2 + prior, and each global against the final chi2 (one valley or several?).
  python prism_share_multistart.py <prefix> <out png>
"""
import sys, glob, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    prefix, out = sys.argv[1:3]
    rows = []
    for f in sorted(glob.glob(f'{prefix}_s*.npz')):
        d = np.load(f)
        s = json.loads(str(d['summary']))
        rows.append(dict(seed=int(f.split('_s')[-1][:-4]), total=float(d['total']),
                         chi2=json.loads(str(d['chi2'])), **s))
    rows.sort(key=lambda r: r['total'])
    best = rows[0]['total']
    print(f"{'seed':>4} {'chi2+prior':>11} {'x best':>7}  L    full   split(r-1 r+1 h d lost)   "
          'halo(eta Lr Lc)  b_glob(h u,u2 | v | d)')
    for r in rows:
        print(f"{r['seed']:4d} {r['total']:11.4g} {r['total']/best:7.2f} {r['L']:5.0f} "
              f"{r['full']:6.0f}  {r['split']}  {r['halo']}  {r['b_glob']}")
    names = ['L', 'full', 'split r-1', 'split r+1', 'split h', 'split d', 'lost', 'halo eta',
             'halo L_row', 'halo L_col', 'b_h1', 'b_h2', 'b_v1', 'b_v2', 'b_d1', 'b_d2']

    def values(r):
        b = np.asarray(r['b_glob']).ravel()
        return [r['L'], r['full'], *r['split'], *r['halo'], *b]
    X = np.array([values(r) for r in rows])
    y = np.array([r['total'] for r in rows])/best
    fig, axes = plt.subplots(4, 4, figsize=(14, 11))
    for k, ax in enumerate(axes.flat):
        ax.scatter(X[:, k], y, c=np.log10(y), cmap='viridis_r', s=25)
        ax.set_yscale('log')
        ax.set_title(names[k], fontsize=9)
        if k % 4 == 0:
            ax.set_ylabel('chi2 / best')
        ax.grid(alpha=0.3)
    fig.suptitle(f'{len(rows)} random starts, reduced problem: final chi2 against each global')
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print('saved', out)


if __name__ == '__main__':
    main()
