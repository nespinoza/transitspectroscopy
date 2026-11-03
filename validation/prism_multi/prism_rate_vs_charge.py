"""Is the non-linearity a function of charge alone? For one pixel, if what it records depends only
on what it holds, the local slope of its ramp, d ln(increment)/dx, is the same function of the
counts x in every visit, whatever the flux. Per dataset, for chosen rows of the fit window
(columns averaged), between consecutive groups from group 2 on (group 1 carries the reset
offset), while the pixel and its row neighbours stay below 45k DN; plotted against the counts,
coloured by the pixel's first-group increment (flux). A spread at fixed counts that follows flux
means the loss depends on rate or time, not only on charge.
  python prism_rate_vs_charge.py <ramps dir> <first col> <last col + 1> <rows (window, comma)>
      <out png> [<fit npz> [reduced]]   (with a fit: its simulated ramps as crosses, red)
Settings from the PRISM_* environment, as for the fit. Run from validation/.
"""
import sys
from pathlib import Path
import numpy as np
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M                                        # noqa: E402


def model_ramps(P, fit_npz, reduced):
    """Simulated ramps (groups, rows, columns) of every dataset from a fit."""
    M.ROOM0 = 1e6
    if reduced:
        import prism_share_reduced as R
        prob = R.ReducedProblem(P, M.DATASETS)
    else:
        prob = M.Problem(P, M.DATASETS)
    v = prob.unpack(jnp.asarray(np.load(fit_npz)['theta']))
    b, g, full, knee, bloom = prob.physical(v)
    return {t: np.asarray(M.simulate(prob.lam(v, t), b, g, full, knee, bloom,
                                     len(P['states'][t]['x']), prob.n_sub[t], v['tau'][i]))
            for i, t in enumerate(M.DATASETS)}


def slopes(ramps, r, cols, gate):
    """(counts, slope per kDN, flux, dataset, sd) per pair of groups; gate: the data ramps."""
    pts = []
    for t in M.DATASETS:
        x = ramps[t][:, :, cols]
        xg = gate[t][:, :, cols]
        n = len(x)
        inc = np.diff(np.r_[np.zeros((1,) + x.shape[1:]), x], axis=0)
        incg = np.diff(np.r_[np.zeros((1,) + x.shape[1:]), xg], axis=0)
        for k in range(2, n):
            ok = (xg[k, r - 1:r + 2] < 45e3).all(0) & (incg[k, r] > 0.5*incg[1, r])
            if ok.sum() < 3:
                continue
            slope = np.log(inc[k, r, ok]/inc[k - 1, r, ok])/(0.5*(x[k, r, ok] - x[k - 2, r, ok]))
            pts.append((x[k - 1, r, ok].mean(), 1e3*slope.mean(), incg[0, r, ok].mean(), t,
                        1e3*slope.std()/np.sqrt(ok.sum())))
    return pts


def main():
    directory, c0, c1, rows, out = sys.argv[1:6]
    rows = [int(r) for r in rows.split(',')]
    P = M.prepare(directory, (int(c0), int(c1)))
    cols = np.nonzero(P['use'].any(0))[0]
    data = {t: P['states'][t]['x'] for t in M.DATASETS}
    model = (model_ramps(P, sys.argv[6], len(sys.argv) > 7 and sys.argv[7] == 'reduced')
             if len(sys.argv) > 6 else None)
    fig, axes = plt.subplots(1, len(rows), figsize=(6*len(rows), 4.5), squeeze=False)
    for ax, r in zip(axes[0], rows):
        if model is not None:
            qm, sm = zip(*[(p[0], p[1]) for p in slopes(model, r, cols, data)])
            ax.plot(qm, sm, 'rx', ms=4, zorder=4, label='fit')
        pts = slopes(data, r, cols, data)
        q, s, f, names, e = zip(*pts)
        sc = ax.scatter(q, s, c=np.log10(f), cmap='viridis', s=18, zorder=3)
        ax.errorbar(q, s, e, fmt='none', ecolor='0.6', lw=0.6, zorder=2)
        for t in sorted(set(names)):
            k = [i for i, nm in enumerate(names) if nm == t]
            ax.plot(np.array(q)[k], np.array(s)[k], '-', color='0.7', lw=0.6, zorder=1)
            ax.annotate(t, (q[k[-1]], s[k[-1]]), fontsize=5)
        ax.axhline(0, color='k', lw=0.5)
        ax.set_xlabel('counts (DN), middle of the pair of groups')
        ax.set_ylabel('d ln(increment) / d counts (per kDN)')
        ax.set_title(f'window row {r} (columns averaged)', fontsize=10)
        ax.grid(alpha=0.3)
        fig.colorbar(sc, ax=ax, label='log10 first-group increment (DN)')
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print('saved', out)


if __name__ == '__main__':
    main()
