"""Profile of one global parameter of a reduced fit: pinned at each value, everything else (other
globals, per-pixel terms, light, bias, tau) refitted on a narrow window, from a wide-window fit's
globals (per-pixel terms from zero). A plain scan with the light held fixed is unfair: a term that
changes the ramps from the first group is partly undone by the light map.
  python prism_share_profile.py <start npz> <first col> <last col + 1> <start first col>
      <start last col + 1> <global name> <flat index> <iterations> <out prefix> <value> [...]
(start cols: the window of the start fit.) Settings from the PRISM_* environment, as for the
fit. Saves <out prefix>_<value>.npz (theta, total, chi2 per dataset); resumes from it if present.
Run from validation/.
"""
import sys, json, time
from pathlib import Path
import numpy as np
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M                                        # noqa: E402
import prism_share_reduced as R                                      # noqa: E402

PIN_SD = 1e-3                                       # prior width that holds the pinned value


class Pinned(R.ReducedProblem):
    """Reduced problem with one global held at a value by a narrow prior."""

    def __init__(self, P, datasets, name, index, value):
        super().__init__(P, datasets)
        self.pin = (name, index, value)

    def prior(self, v):
        name, index, value = self.pin
        return jnp.concatenate([super().prior(v),
                                jnp.atleast_1d((v[name].ravel()[index] - value)/PIN_SD)])


def main():
    start_npz, c0, c1, s0, s1, name, index, iterations, prefix = sys.argv[1:10]
    values = [float(x) for x in sys.argv[10:]]
    M.ROOM0, M.Q_ON_FIX = 1e6, None
    wide = R.ReducedProblem(M.prepare('runs/prism_multi', (int(s0), int(s1))), M.DATASETS)
    v_wide = wide.unpack(jnp.asarray(np.load(start_npz)['theta']))
    P = M.prepare('runs/prism_multi', (int(c0), int(c1)))
    for value in values:
        t0 = time.time()
        prob = Pinned(P, M.DATASETS, name, int(index), value)
        start = {k: np.asarray(v_wide[k]) for k, _ in R.GLOBALS}
        start[name] = start[name].copy()
        start[name].flat[int(index)] = value
        start['tau'] = np.asarray(v_wide['tau'])
        for k, s in prob.sizes:
            if k not in start:
                start[k] = np.zeros(s)
        theta0 = prob.pack({k: jnp.asarray(x) for k, x in start.items()})
        if Path(f'{prefix}_{value}.npz').exists():                  # resume
            theta0 = jnp.asarray(np.load(f'{prefix}_{value}.npz')['theta'])
        theta = M.levenberg_marquardt(prob, theta0,
                                      int(iterations), t0, f'{name}[{index}] = {value}')
        parts = {k: np.asarray(x) for k, x in prob.residuals(theta, split=True).items()}
        chi2 = {t: float(parts[t] @ parts[t])/parts[t].size for t in M.DATASETS}
        total = float(sum(parts[k] @ parts[k] for k in parts))
        print(f'{name}[{index}] = {value}: chi2 + prior {total:.5g}; chi2/obs '
              f'{ {t: round(c) for t, c in chi2.items()} }; '
              f'{R.globals_summary(prob, theta)}', flush=True)
        np.savez(f'{prefix}_{value}.npz', theta=np.asarray(theta), total=total,
                 chi2=json.dumps(chi2))


if __name__ == '__main__':
    main()
