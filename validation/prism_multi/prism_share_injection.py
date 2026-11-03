"""Injection-recovery of WASP-39 b depths through a detector fit: is the depth extraction able to
return known depths? The out-of-transit ramps are simulated with the fitted detector and light
lowered per column by the SOSS depths; the in-transit extraction (detector, tau and offsets fixed
at the visit's, light fitted: prism_share_depth_tied.py) is run on them. Two versions: noiseless
(the model exactly right), and with the out-of-transit misfit (data - model) added, as if the
model's error were the same in and out of transit (same visit, nearly the same light).
INJECT_RING_FIXED=1: the padding pixels (not fitted) keep their light in the injection too.
  python prism_share_injection.py <ramps dir> <fit npz> <first col> <last col + 1> [ROOM0]
Settings from the PRISM_* environment, as for the fit. Run from validation/.
"""
import sys, os, time
from pathlib import Path
import numpy as np
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M                                        # noqa: E402
import prism_share_depth_tied as T                                   # noqa: E402

RING_FIXED = os.environ.get('INJECT_RING_FIXED', '0') == '1'


def main():
    directory, fit_npz, c0, c1 = sys.argv[1:5]
    M.ROOM0 = float(sys.argv[5]) if len(sys.argv) > 5 else 1e6
    t0 = time.time()
    P = M.prepare(directory, (int(c0), int(c1)))
    prob = M.Problem(P, M.DATASETS)
    v = prob.unpack(jnp.asarray(np.load(fit_npz)['theta']))
    b, g, full, knee, bloom = prob.physical(v)
    i = M.DATASETS.index('wasp39')
    soss = {o: np.load(M.RUNS/f'soss/spectrum_self_ld_order{o}.npz') for o in (1, 2)}
    soss_depth = {round(e, 2): d for o in (2, 1) for e, d in zip(soss[o]['edges'][:-1],
                                                                 soss[o]['depth'])}
    dep_col = np.array([soss_depth.get(round(float(P['edges'][k]), 2), np.nan)
                        if k < len(P['edges']) else np.nan for k in P['column_bin']])
    dep_col = np.where(np.isfinite(dep_col), dep_col, np.nanmedian(dep_col))
    lam_out = prob.lam(v, 'wasp39')
    dim = 1 - jnp.asarray(dep_col)[None, :]*jnp.ones(prob.shape)
    if RING_FIXED:                     # only the fitted pixels dim (what the extraction can do)
        dim = prob.put(jnp.ones(prob.shape), dim.ravel()[prob.idx])
    lam_in = lam_out*dim
    n_g = P['states']['wasp39']['x'].shape[0]

    def increments(lam):
        x = M.simulate(lam, b, g, full, knee, bloom, n_g, prob.n_sub['wasp39'], v['tau'][i])
        m = jnp.diff(jnp.concatenate([jnp.zeros((1,) + prob.shape), x]), axis=0)
        return m.reshape(n_g, -1)[:, prob.idx].at[0].add(60.*v['e_bias_wasp39'])
    m_out, m_in = increments(lam_out), increments(lam_in)
    misfit = prob.obs['wasp39'][0] - m_out                            # data - model, out
    detector = {k: v[k] for k in M.DETECTOR if k in v}
    prob_in = M.Problem(P, ('wasp39_in',), detector)
    prob_in.lam0['wasp39_in'] = lam_in                 # ring at the injected light; e_lam = 0 true
    fixed = {'tau': v['tau'][i][None], 'e_bias_wasp39_in': v['e_bias_wasp39']}
    white = prob_in.obs['wasp39_in'][1]
    injected = None
    e_true = jnp.zeros(prob.n)
    for name, d in (('noiseless', m_in), ('with the out-of-transit misfit', m_in + misfit)):
        prob_in.obs['wasp39_in'] = (d, white)
        tied = T.LightOnly(prob_in, fixed)
        r_true = np.asarray(tied.residuals(e_true))
        print(f'{name}: chi2/obs at the injected light {float(r_true @ r_true)/r_true.size:.3f}',
              flush=True)
        e_lam = M.levenberg_marquardt(tied, jnp.full(prob.n, -0.5), 30, t0, name)
        th = tied.full(e_lam)
        r = np.asarray(prob_in.residuals(th, split=True)['wasp39_in'])
        dep = T.depths(P, prob, v, prob_in, th)
        rec = np.array([row['model'] for row in dep['table']])
        if injected is None:            # injected depth per bin, column-weighted as extracted
            rows = slice(10 - P['r0'], 21 - P['r0'])
            lo, li = np.asarray(lam_out), np.asarray(lam_in)
            injected = []
            for k in range(len(P['edges'])):
                cols = np.r_[False, P['column_bin'][1:-1] == k, False]
                if cols.any():
                    injected.append(1e6*(1 - li[rows][:, cols].sum()/lo[rows][:, cols].sum()))
            injected = np.array(injected)
        diff = rec - injected
        print(f'{name}: chi2/obs {float(r @ r)/r.size:.2f}; recovered - injected: rms '
              f'{diff.std():.0f} ppm, mean {diff.mean():.0f}, max |{np.abs(diff).max():.0f}|',
              flush=True)
        for row, inj in zip(dep['table'], injected):
            print(f"    bin {row['bin']:.2f}: injected {inj:.0f}, recovered {row['model']:.0f}",
                  flush=True)


if __name__ == '__main__':
    main()
