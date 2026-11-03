"""Can the data separate the response non-linearity from sharing at a detector fit? Fisher matrix
J^T J of the whitened residuals (priors included), accumulated one dataset at a time; covariance =
its inverse. Per pixel, at charge Q: f_g(Q) (non-linearity) and S(Q) = sum over orientations of
b1 u + b2 u^2 (sharing); their posterior sd marginalised over everything else, the sd with every
other parameter held fixed (conditional), and their correlation.
  python prism_share_degeneracy.py <ramps dir> <fit npz> <first col> <last col + 1> <out npz>
      [ROOM0 (1e6)]
Settings from the PRISM_* environment, as for the fit. Run from validation/.
"""
import sys, time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M                                        # noqa: E402

Q_EVAL = (20e3, 30e3, 40e3)


def fisher(prob, theta):
    """J^T J, one dataset (block of rows) at a time."""
    A = np.zeros((prob.n_par, prob.n_par))
    for i, t in enumerate(prob.datasets):
        t0 = time.time()
        other = {f'e_{k}_{u}' for u in prob.datasets if u != t for k in ('lam', 'bias')}
        cols = np.concatenate([np.arange(o, o + k) for name, (o, k) in prob.offsets.items()
                               if name not in other])

        def part(sub, cols=cols, i=i, t=t):
            return prob.data_residual(prob.unpack(theta.at[cols].set(sub)), i, t)
        J = np.asarray(jax.jit(jax.jacfwd(part))(theta[cols]))
        A[np.ix_(cols, cols)] += J.T @ J
        print(f'{t}: {J.shape}, {time.time() - t0:.0f} s', flush=True)
    Jp = np.asarray(jax.jit(jax.jacfwd(lambda th: prob.prior(prob.unpack(th))))(theta))
    return A + Jp.T @ Jp


def main():
    directory, fit_npz, c0, c1, out = sys.argv[1:6]
    M.ROOM0 = float(sys.argv[6]) if len(sys.argv) > 6 else 1e6
    P = M.prepare(directory, (int(c0), int(c1)))
    prob = M.Problem(P, M.DATASETS)
    theta = jnp.asarray(np.load(fit_npz)['theta'])
    v = prob.unpack(theta)
    A = fisher(prob, theta)
    cov = np.linalg.inv(A)
    n = prob.n
    o_g, o_b = prob.offsets['e_g'][0], prob.offsets['b_log'][0]
    b = M.B0*np.exp(np.asarray(v['b_log']))                         # (3, 2, n)
    peak = np.max([np.asarray(P['states'][t]['x'][-1]).ravel()[prob.idx] for t in M.DATASETS],
                  0)
    res = dict(peak=peak, rows=prob.idx // P['shape'][1] + P['r0'],
               cols=prob.idx % P['shape'][1] + P['c0'], q=np.array(Q_EVAL))
    for name in ('sd_g', 'sd_g_cond', 'sd_s', 'sd_s_cond', 'corr'):
        res[name] = np.zeros((len(Q_EVAL), n))
    for p in range(n):
        ig = o_g + np.arange(M.N_GHOST)*n + p                        # e_g[k, p]
        ib = o_b + np.arange(6)*n + p                                # b_log[o, j, p]
        idx = np.r_[ig, ib]
        C = cov[np.ix_(idx, idx)]
        Ainv_c = np.linalg.inv(A[np.ix_(idx, idx)])                  # others held fixed
        for k, q in enumerate(Q_EVAL):
            u = q/M.U
            grad_g = np.r_[M.GHOST_SCALE*u**(np.arange(M.N_GHOST) + 1), np.zeros(6)]
            grad_s = np.r_[np.zeros(M.N_GHOST), (b[:, :, p]*np.array([u, u**2])).ravel()]
            vg, vs, cgs = grad_g @ C @ grad_g, grad_s @ C @ grad_s, grad_g @ C @ grad_s
            res['sd_g'][k, p], res['sd_s'][k, p] = np.sqrt(vg), np.sqrt(vs)
            res['corr'][k, p] = cgs/np.sqrt(vg*vs)
            res['sd_g_cond'][k, p] = np.sqrt(grad_g @ Ainv_c @ grad_g)
            res['sd_s_cond'][k, p] = np.sqrt(grad_s @ Ainv_c @ grad_s)
    np.savez(out, **res)
    for lo, hi in ((20e3, 40e3), (40e3, 1e6)):
        m = (peak >= lo) & (peak < hi)
        for k, q in enumerate(Q_EVAL):
            print(f'peak {lo/1e3:.0f}-{hi/1e3:.0f}k ({m.sum()} px), Q {q/1e3:.0f}k: f_g sd '
                  f'{np.median(res["sd_g"][k, m]):.4f} (conditional '
                  f'{np.median(res["sd_g_cond"][k, m]):.4f}); S sd '
                  f'{np.median(res["sd_s"][k, m]):.4f} (cond '
                  f'{np.median(res["sd_s_cond"][k, m]):.4f}); corr median '
                  f'{np.median(res["corr"][k, m]):.3f}, |corr| > 0.9: '
                  f'{np.mean(np.abs(res["corr"][k, m]) > 0.9):.2f}', flush=True)
    for k, q in enumerate(Q_EVAL):
        u = q/M.U
        print(f'prior alone: f_g sd at {q/1e3:.0f}k '
              f'{M.GHOST_SCALE*np.sqrt(np.sum(u**(2*(np.arange(M.N_GHOST) + 1)))):.4f}')
    print('saved', out)


if __name__ == '__main__':
    main()
