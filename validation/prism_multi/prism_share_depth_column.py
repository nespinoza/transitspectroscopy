"""WASP-39 b depths with the detector model applied in transit (option B): the detector fitted out
of transit (prism_share_model.py) is held fixed, and the light reaching each pixel on the flat
bottom is the out-of-transit light dimmed by one depth per column,
lambda_in = lambda_out (1 - delta_column), instead of a free rate per pixel. Free: delta per
region column (the ring columns take their neighbour's), the bias per pixel and tau.
  python prism_share_depth_column.py <ramps dir> <fit npz> <out prefix> <first column>
      <last column + 1> [ROOM0 of the fit (0.01)] [fixed Q_on of the fit; - for free]
      [iterations (60)]
Depth per bin = 1 - sum lambda_in/sum lambda_out over rows 10-20 (flat-bottom depth: limb
darkening makes it ~1.09 (Rp/Rs)^2, so it compares with the group cut, or with SOSS times
I(mu)/<I>; b = 0.45 assumed).
"""
import sys, json, time
from pathlib import Path
import numpy as np
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M  # noqa: E402

IMPACT = 0.45


class ColumnDepthProblem(M.Problem):
    """In-transit residuals with lambda_in = lambda_out (1 - delta_column)."""

    def __init__(self, P, detector, lam_out):
        super().__init__(P, ('wasp39_in',), detector)
        n_col = self.shape[1] - 2
        self.sizes = [('tau', (1,)), ('delta', (n_col,)), ('e_bias_wasp39_in', (self.n,))]
        self.n_par = int(sum(np.prod(s) for _, s in self.sizes))
        self.offsets = dict(zip([name for name, _ in self.sizes],
                                zip(np.cumsum([0] + [int(np.prod(s)) for _, s in self.sizes]),
                                    [int(np.prod(s)) for _, s in self.sizes])))
        self.lam_out = jnp.asarray(lam_out)

    def lam(self, v, t):
        d = jnp.concatenate([v['delta'][:1], v['delta'], v['delta'][-1:]])  # ring = neighbour
        return self.lam_out*(1 - d)[None, :]

    def prior(self, v):
        return jnp.concatenate([v['tau']/0.1, v['e_bias_wasp39_in']])


def main():
    directory, fit_npz, prefix, c_start, c_end = sys.argv[1:6]
    if len(sys.argv) > 6:
        M.ROOM0 = float(sys.argv[6])
    if len(sys.argv) > 7 and sys.argv[7] != '-':
        M.Q_ON_FIX = float(sys.argv[7])
    iterations = int(sys.argv[8]) if len(sys.argv) > 8 else 60
    t0 = time.time()
    P = M.prepare(directory, (int(c_start), int(c_end)))
    fit = np.load(fit_npz)
    prob = M.Problem(P, M.DATASETS)
    v = prob.unpack(jnp.asarray(fit['theta']))
    detector = {k: v[k] for k in ('b_log', 'e_g', 'e_full', 'full_z', 'z_on', 'alpha', 'beta',
                                  'bloom_logit')}
    lam_out = np.asarray(prob.lam(v, 'wasp39'))
    cp = ColumnDepthProblem(P, detector, lam_out)
    start = {'tau': v['tau'][M.DATASETS.index('wasp39')][None],
             'delta': jnp.full(cp.shape[1] - 2, 0.022),
             'e_bias_wasp39_in': v['e_bias_wasp39']}
    theta = M.levenberg_marquardt(cp, cp.pack(start), iterations, t0,
                                  'in-transit fit, one depth per column')
    r = np.asarray(cp.residuals(theta, split=True)['wasp39_in'])
    n_obs = r.size
    chi2 = float(r @ r)/n_obs
    # per-column uncertainty from the curvature (scaled by chi2/obs)
    J = cp.jacobian()(theta)
    cov = np.linalg.inv(J.T @ J)*chi2
    o, k = cp.offsets['delta']
    delta_col = np.asarray(theta[o:o + k])
    delta_col_err = np.sqrt(np.diag(cov)[o:o + k])
    # per-column group-cut reference
    rows = slice(10 - P['r0'], 21 - P['r0'])
    li, lo = P['lam_cut']['wasp39_in'], P['lam_cut']['wasp39_out']
    cut_col = 1 - li[rows].sum(0)/lo[rows].sum(0)
    # per bin: 1 - sum lambda_in/sum lambda_out (flux-weighted mean of the columns' deltas)
    lam_in = np.asarray(cp.lam(cp.unpack(theta), 'wasp39_in'))
    delta = np.full(len(P['edges']) + 1, np.nan)
    delta_err = np.full(len(P['edges']) + 1, np.nan)
    w_col = lam_out[rows].sum(0)[1:-1]
    for i in range(len(P['edges'])):
        cols = P['column_bin'][1:-1] == i
        if cols.any():
            m = np.r_[False, cols, False]
            delta[i] = 1 - lam_in[rows][:, m].sum()/lam_out[rows][:, m].sum()
            w = np.where(cols, w_col, 0)/w_col[cols].sum()
            delta_err[i] = np.sqrt(w @ cov[o:o + k, o:o + k] @ w)
    soss = {q: np.load(M.RUNS/f'soss/spectrum_self_ld_order{q}.npz') for q in (1, 2)}
    soss_depth, soss_flat = {}, {}
    mu = np.sqrt(1 - IMPACT**2)
    for q in (2, 1):
        s = soss[q]
        u1, u2 = 2*np.sqrt(s['q1'])*s['q2'], np.sqrt(s['q1'])*(1 - 2*s['q2'])
        ratio = (1 - u1*(1 - mu) - u2*(1 - mu)**2)/(1 - u1/3 - u2/6)
        for e, d, f in zip(s['edges'][:-1], s['depth'], ratio):
            soss_depth[round(float(e), 2)] = float(d)
            soss_flat[round(float(e), 2)] = float(d*f)
    depths = M.depth_bins(delta, P, soss_depth, delta_err)
    for row in depths['table']:
        row['soss_flat'] = 1e6*soss_flat.get(row['bin'], np.nan)
    diff_cut = np.array([row['model'] - row['cut'] for row in depths['table']])
    diff_flat = np.array([row['model'] - row['soss_flat'] for row in depths['table']])
    print(f'in transit chi2/obs {chi2:.2f} ({n_obs} observations); model - cut: mean '
          f'{diff_cut.mean():.0f}, rms {np.sqrt((diff_cut**2).mean()):.0f}; model - SOSS flat '
          f'bottom: mean {diff_flat.mean():.0f}, rms {np.sqrt((diff_flat**2).mean()):.0f}',
          flush=True)
    for row in depths['table']:
        print('   ', {kk: round(x) if kk != 'bin' else x for kk, x in row.items()}, flush=True)
    print('per column (column, delta, error, cut):', flush=True)
    for j in range(k):
        print(f'    {P["c0"] + 1 + j}: {1e6*delta_col[j]:.0f} +- {1e6*delta_col_err[j]:.0f}'
              f'  cut {1e6*cut_col[j + 1]:.0f}', flush=True)
    json.dump(dict(fit=fit_npz, chi2_in=chi2, depths=depths,
                   delta_col=delta_col.tolist(), delta_col_err=delta_col_err.tolist(),
                   cut_col=cut_col[1:-1].tolist(), impact=IMPACT),
              open(f'{prefix}.json', 'w'), indent=1)
    np.savez_compressed(f'{prefix}.npz', theta=np.asarray(theta), lam_in=lam_in,
                        lam_out=lam_out)
    print(f'saved {prefix}; {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
