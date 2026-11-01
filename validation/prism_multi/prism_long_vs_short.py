"""Long ramps (WD 0145+234, 33 groups; Kepler-51, 17 groups) against the response of the same
pixels measured by the 4-7 group ramps, in the observed-vs-linear view, without CRDS.

1. Short ramps: per detector pixel one response x = b + f_i(lambda (g + tau)),
   f_i(Q) = Q (1 + sum_k a_ik (Q/U)^k), with a rate and bias per pixel and dataset
   (prism_count_only_test.py, count-only).
2. Long ramps, pixels with an f_i: rate and bias fitted on the groups below Q_FIT only, where all
   datasets agree; then observed against linear counts lambda t over the whole ramp, and
   observed / (b + f_i(Q)) - 1 (beyond the short ramps' largest Q, f_i is extrapolated: drawn
   open).
  python prism_long_vs_short.py <out png> <long labels, comma> <short label> [<short label> ...]
Run from validation/.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_count_only_test as T                                    # noqa: E402

Q_FIT = 15000.
COLORS = {'wd0145': 'tab:blue', 'kepler51': 'tab:orange'}


def response(q, a):
    u = q/T.U
    return q*(1 + sum(a[..., k]*u**(k + 1) for k in range(T.NA)))


def fit_short(pix):
    """Count-only fit of the short ramps: per-pixel a, per (pixel, dataset) lambda and b, tau."""
    n_p = len(pix)
    keys = sorted({(p['row'], p['col']) for p in pix})
    upix = np.array([keys.index((p['row'], p['col'])) for p in pix])
    n_u = len(keys)
    obs = np.concatenate([np.diff(np.r_[0., p['x']]) for p in pix])
    sig = np.concatenate([1.25*np.sqrt(np.maximum(np.diff(np.r_[0., p['x']]), 0)/T.GAIN
                                       + 2*T.READ**2)/np.sqrt(p['n_int']) for p in pix])
    owner = np.concatenate([np.full(len(p['x']), i) for i, p in enumerate(pix)])
    group = np.concatenate([np.arange(1, len(p['x']) + 1) for p in pix]).astype(float)
    first = np.r_[True, owner[1:] != owner[:-1]]
    oa = 2*n_p

    def resid(theta):
        lam, b = np.exp(theta[:n_p])[owner], theta[n_p:oa][owner]
        a = theta[oa:oa + n_u*T.NA].reshape(n_u, T.NA)[upix[owner]]
        tau = theta[-1]
        x = b + response(lam*(group + tau), a)
        x_prev = b + response(lam*(group - 1 + tau), a)
        return (obs - (x - np.where(first, 0., x_prev)))/sig

    sparsity = lil_matrix((len(obs), oa + n_u*T.NA + 1), dtype=int)
    for k, i in enumerate(owner):
        sparsity[k, i] = sparsity[k, n_p + i] = 1
        sparsity[k, oa + upix[i]*T.NA:oa + (upix[i] + 1)*T.NA] = 1
    sparsity[:, -1] = 1
    start = np.r_[np.log([p['x'][0] for p in pix]), np.zeros(n_p), np.zeros(n_u*T.NA), 0.]
    res = least_squares(resid, start, jac_sparsity=sparsity, x_scale='jac', max_nfev=200)
    a = res.x[oa:oa + n_u*T.NA].reshape(n_u, T.NA)
    q_max = np.zeros(n_u)
    lam = np.exp(res.x[:n_p])
    for i, p in enumerate(pix):
        q_max[upix[i]] = max(q_max[upix[i]], lam[i]*(len(p['x']) + res.x[-1]))
    print(f'short ramps: {n_u} pixels, chi2/dof {2*res.cost/(len(obs) - len(res.x)):.1f}',
          flush=True)
    return dict(zip(keys, a)), dict(zip(keys, q_max)), float(res.x[-1])


def main():
    out, long_labels, short = sys.argv[1], sys.argv[2].split(','), sys.argv[3:]
    a_of, q_max_of, tau = fit_short([p for label in short for p in T.load(label)])
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for label in long_labels:
        color = COLORS.get(label, 'k')
        all_q, all_dev, all_in = [], [], []
        for p in T.load(label):
            key = (p['row'], p['col'])
            if key not in a_of:
                continue
            g = np.arange(1, len(p['x']) + 1, dtype=float)

            def resid(th):
                return (p['x'] - th[1] - response(np.exp(th[0])*(g + tau), a_of[key]))[
                    p['x'] < Q_FIT]
            if (p['x'] < Q_FIT).sum() < 3:
                continue
            th = least_squares(resid, [np.log(p['x'][0]), 0.]).x
            q = np.exp(th[0])*(g + tau)
            model = th[1] + response(q, a_of[key])
            all_q.append(q)
            all_dev.append(p['x']/model - 1)
            all_in.append(q <= q_max_of[key])
            axes[0].plot(q, p['x'], '-', color=color, lw=0.3, alpha=0.3)
        q, dev, inside = map(np.concatenate, (all_q, all_dev, all_in))
        axes[1].scatter(q[inside], 1e3*dev[inside], s=5, alpha=0.4, color=color)
        axes[1].scatter(q[~inside], 1e3*dev[~inside], s=5, alpha=0.4, facecolor='none',
                        edgecolor=color)
        edges = np.arange(0, 5.5e4, 2500.)
        idx = np.digitize(q[inside], edges)
        med = [np.median(1e3*dev[inside][idx == i]) if (idx == i).sum() > 5 else np.nan
               for i in range(1, len(edges))]
        axes[1].plot(edges[:-1] + 1250, med, 'o-', color=color, lw=2.5,
                     label=f'{label}: {len(all_q)} pixels')
        print(label, len(all_q), 'pixels; median deviation per 5k (x1e-3):',
              np.round(med[1::2], 1).tolist(), flush=True)
    axes[0].plot([0, 6e4], [0, 6e4], 'k:', lw=0.8)
    axes[0].set_xlabel('linear counts lambda t (DN)')
    axes[0].set_ylabel('observed counts (DN)')
    axes[0].set_title('long ramps, rates from the groups below 15k DN')
    axes[1].axhline(0, color='k', lw=0.5)
    axes[1].axvline(Q_FIT, color='k', ls=':', lw=0.8)
    axes[1].set_ylim(-20, 30)
    axes[1].set_xlabel('linear counts lambda t (DN)')
    axes[1].set_ylabel('observed / short-ramp response of the same pixel - 1 (x1e-3)')
    axes[1].set_title('long vs 4-7 group ramps, same pixels (open: response extrapolated)')
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print('saved', out)


if __name__ == '__main__':
    main()
