"""Charge gained above and below unsaturated cores, data vs a detector fit: per column whose
brightest row stays below 45k DN, the change of the increment (DN per group) from group 2 to the
last group in rows core-2 .. core+2, medians in bins of the core's group-2 increment. The core's
own loss is mostly unrecorded charge; the neighbours' gains are what migrates to them.
  python prism_share_vertical_gain.py <ramps dir> <fit npz> <first col> <last col + 1>
      <dataset,...> [reduced]
Settings from the PRISM_* environment, as for the fit. Run from validation/.
"""
import sys
from pathlib import Path
import numpy as np
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M                                        # noqa: E402

BINS = ((0, 3e3), (3e3, 6e3), (6e3, 1.2e4), (1.2e4, 1e9))


def gains(x, core, ok):
    """Rows core-2 .. core+2: last minus group-2 increment, per usable column."""
    zero = np.zeros((1,) + x.shape[1:])
    inc = np.diff(np.r_[zero, x], axis=0)
    d = inc[-1] - inc[1]
    cols = np.nonzero(ok)[0]
    return np.array([[d[core[j] + k, j] for k in range(-2, 3)] for j in cols])


def main():
    directory, fit_npz, c0, c1, shown = sys.argv[1:6]
    reduced = len(sys.argv) > 6 and sys.argv[6] == 'reduced'
    M.ROOM0 = 1e6
    P = M.prepare(directory, (int(c0), int(c1)))
    if reduced:
        import prism_share_reduced as R
        prob = R.ReducedProblem(P, M.DATASETS)
    else:
        prob = M.Problem(P, M.DATASETS)
    v = prob.unpack(jnp.asarray(np.load(fit_npz)['theta']))
    b, g, full, knee, bloom = prob.physical(v)
    for t in shown.split(','):
        i = M.DATASETS.index(t)
        xd = P['states'][t]['x']
        n = len(xd)
        xm = np.asarray(M.simulate(prob.lam(v, t), b, g, full, knee, bloom, n, prob.n_sub[t],
                                   v['tau'][i]))
        inc1 = xd[1] - xd[0]
        core = np.argmax(inc1, 0)
        ok = ((core >= 2) & (core <= prob.shape[0] - 3) & (xd[-1].max(0) < 45e3)
              & np.array([P['use'][max(c - 2, 0):c + 3, j].all() for j, c in enumerate(core)]))
        level = inc1[core, np.arange(len(core))][ok]
        gd, gm = gains(xd, core, ok), gains(xm, core, ok)
        print(t, f'{n} groups, {ok.sum()} columns')
        for lo, hi in BINS:
            k = (level >= lo) & (level < hi)
            if k.sum() < 2:
                continue
            fd, fm = np.median(gd[k], 0), np.median(gm[k], 0)
            print(f'  core {lo/1e3:.0f}-{hi/1e3:.0f}k (n {k.sum()}): rows -2..+2 data '
                  + ' '.join(f'{a:6.0f}' for a in fd) + ' | model '
                  + ' '.join(f'{a:6.0f}' for a in fm), flush=True)


if __name__ == '__main__':
    main()
