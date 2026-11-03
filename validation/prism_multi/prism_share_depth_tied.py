"""WASP-39 b depths of a detector fit with the in-transit ramps tied to the out-of-transit visit:
the detector, tau and the per-pixel offsets (e_bias) fixed at their out-of-transit values, only
the light (e_lam) fitted in transit (same visit, same resets). The padding ring takes the
in-transit light map (it dims as the sky does). Compared with SOSS.
  python prism_share_depth_tied.py <ramps dir> <fit npz> <first col> <last col + 1> [ROOM0]
Settings from the PRISM_* environment, as for the fit. Run from validation/.
"""
import sys, time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M                                        # noqa: E402


class LightOnly:
    """The in-transit problem as a function of e_lam alone (tau, e_bias fixed)."""

    def __init__(self, prob_in, fixed):
        self.prob_in, self.fixed = prob_in, fixed

    def full(self, e_lam):
        return self.prob_in.pack({**self.fixed, 'e_lam_wasp39_in': e_lam})

    def residuals(self, e_lam):
        return self.prob_in.residuals(self.full(e_lam))

    def jacobian(self):
        jac = jax.jit(jax.jacfwd(self.residuals))
        return lambda e_lam: np.asarray(jac(e_lam))


def depths(P, prob, v, prob_in, theta_in):
    lam_out = np.asarray(prob.lam(v, 'wasp39'))
    lam_in = np.asarray(prob_in.lam(prob_in.unpack(theta_in), 'wasp39_in'))
    delta = np.full(len(P['edges']) + 1, np.nan)
    rows = slice(10 - P['r0'], 21 - P['r0'])
    for i in range(len(P['edges'])):
        cols = np.r_[False, P['column_bin'][1:-1] == i, False]
        if cols.any():
            delta[i] = 1 - lam_in[rows][:, cols].sum()/lam_out[rows][:, cols].sum()
    soss = {o: np.load(M.RUNS/f'soss/spectrum_self_ld_order{o}.npz') for o in (1, 2)}
    soss_depth = {round(e, 2): d for o in (2, 1) for e, d in zip(soss[o]['edges'][:-1],
                                                                 soss[o]['depth'])}
    return M.depth_bins(delta, P, soss_depth)


def main():
    directory, fit_npz, c0, c1 = sys.argv[1:5]
    M.ROOM0 = float(sys.argv[5]) if len(sys.argv) > 5 else 1e6
    t0 = time.time()
    P = M.prepare(directory, (int(c0), int(c1)))
    prob = M.Problem(P, M.DATASETS)
    d = np.load(fit_npz)
    v = prob.unpack(jnp.asarray(d['theta']))
    detector = {k: v[k] for k in M.DETECTOR if k in v}
    prob_in = M.Problem(P, ('wasp39_in',), detector)
    i = M.DATASETS.index('wasp39')
    fixed = {'tau': v['tau'][i][None], 'e_bias_wasp39_in': v['e_bias_wasp39']}
    tied = LightOnly(prob_in, fixed)
    # start: the out-of-transit light, relative to the in-transit light map of the fitted pixels
    lam_out = prob.lam(v, 'wasp39').ravel()[prob.idx]
    start = (lam_out/prob_in.lam0['wasp39_in'].ravel()[prob.idx]*0.98 - 1)/0.01
    e_lam = M.levenberg_marquardt(tied, start, 30, t0, 'in transit, tied')
    theta_tied = tied.full(e_lam)
    rows = {'tied': theta_tied}          # (a fit file's theta_in is relative to the old ring map)
    for name, th in rows.items():
        r = np.asarray(prob_in.residuals(th, split=True)['wasp39_in'])
        dep = depths(P, prob, v, prob_in, th)
        print(f"{name}: chi2/obs {float(r @ r)/r.size:.1f}; model - SOSS rms "
              f"{dep['model_minus_soss_rms']:.0f} (mean {dep['model_minus_soss_mean']:.0f}); "
              f"cut - SOSS rms {dep['cut_minus_soss_rms']:.0f}", flush=True)
        for row in dep['table']:
            print('   ', {k: x if k == 'bin' or not np.isfinite(x) else round(x)
                          for k, x in row.items()}, flush=True)


if __name__ == '__main__':
    main()
