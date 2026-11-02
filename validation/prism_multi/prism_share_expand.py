"""Start for the full fit (prism_share_model.py) from a reduced-problem solution
(prism_share_reduced.py): the global physics (sharing laws, refusal length, full well, spill
split, halo) and the tau of the datasets in common are copied; every pixel gets the global
sharing law, its CRDS response non-linearity (e_g = 0) and its measured plateau as full well;
light and bias start at the data (e_lam = e_bias = 0).
  python prism_share_expand.py <reduced npz> <out npz> [first col (100)] [last col + 1 (113)]
      [reduced first col (105)] [reduced last col + 1 (108)]
Settings from the PRISM_* environment, as for the full fit. Run from validation/.
"""
import sys
from pathlib import Path
import numpy as np
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_reduced as R                                      # noqa: E402
import prism_share_model as M                                        # noqa: E402


def main():
    src, out = sys.argv[1:3]
    cols = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (100, 113)
    rcols = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (105, 108)
    M.ROOM0 = 1e6
    Pr = M.prepare('runs/prism_multi', rcols)
    red = R.ReducedProblem(Pr, R.SUBSET)
    vr = red.unpack(jnp.asarray(np.load(src)['theta']))
    P = M.prepare('runs/prism_multi', cols)
    prob = M.Problem(P, M.DATASETS)
    n = prob.n
    plateau = P['full'].ravel()[prob.idx]
    full_z = float(vr['full_z'])
    v = {'b_log': np.broadcast_to(np.asarray(vr['b_glob'])[:, :, None], (3, 2, n)).copy(),
         'e_g': np.zeros((M.N_GHOST, n)), 'full_z': full_z,
         'e_full': (plateau - (M.F_REF + 1000*full_z))/600.,
         'z_on': 0., 'alpha': float(vr['alpha']), 'beta': 0.,
         'bloom_logit': np.asarray(vr['bloom_logit']), 'halo': np.asarray(vr['halo']),
         'tau': np.array([float(vr['tau'][R.SUBSET.index(t)]) if t in R.SUBSET else 0.
                          for t in M.DATASETS])}
    v.update({f'e_{k}_{t}': np.zeros(n) for k in ('lam', 'bias') for t in M.DATASETS})
    theta = prob.pack({k: jnp.asarray(x) for k, x in v.items()})
    parts = {k: np.asarray(x) for k, x in prob.residuals(theta, split=True).items()}
    print('chi2/obs at the start', {t: round(float(parts[t] @ parts[t])/parts[t].size, 1)
                                    for t in M.DATASETS}, flush=True)
    print('chi2 + prior', float(sum(parts[k] @ parts[k] for k in parts)), flush=True)
    np.savez(out, theta=np.asarray(theta))
    print('saved', out)


if __name__ == '__main__':
    main()
