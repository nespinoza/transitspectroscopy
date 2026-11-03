"""Which physics a detector fit still misses: every (pixel, group) increment of every dataset is
classed by the pixel's own counted charge at the start of the group and by whether a neighbour
(4-connected) is at its plateau (spilling) during it; per class: share of the total chi2,
chi2/obs, and the median signed miss (data - model)/model increment.
  python prism_share_misfit_classes.py <ramps dir> <fit npz> <first col> <last col + 1>
      [reduced]  (reduced: a prism_share_reduced.py fit)
Settings from the PRISM_* environment, as for the fit. Run from validation/.
"""
import sys
from pathlib import Path
import numpy as np
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M                                        # noqa: E402

SPLIT = True                     # also split the quiet class (own < 20k, no neighbour full)
OWN = ((0, 2e4, 'own < 20k'), (2e4, 4e4, 'own 20-40k'), (4e4, 5e4, 'own 40-50k'),
       (5e4, 1e9, 'own > 50k (full)'))


def main():
    directory, fit_npz, c0, c1 = sys.argv[1:5]
    reduced = len(sys.argv) > 5 and sys.argv[5] == 'reduced'
    M.ROOM0 = 1e6
    P = M.prepare(directory, (int(c0), int(c1)))
    if reduced:
        import prism_share_reduced as R
        prob = R.ReducedProblem(P, M.DATASETS)
    else:
        prob = M.Problem(P, M.DATASETS)
    theta = jnp.asarray(np.load(fit_npz)['theta'])
    v = prob.unpack(theta)
    b, g, full, knee, bloom = prob.physical(v)
    full = np.asarray(full)
    tot = {}
    rows = []
    for i, t in enumerate(M.DATASETS):
        st = P['states'][t]
        xd = st['x']
        n = len(xd)
        xm = np.asarray(M.simulate(prob.lam(v, t), b, g, jnp.asarray(full), knee, bloom, n,
                                   prob.n_sub[t], v['tau'][i]))
        zero = np.zeros((1,) + prob.shape)
        d = np.diff(np.r_[zero, xd], axis=0)
        m = np.diff(np.r_[zero, xm], axis=0)
        m[0] += np.asarray(prob.put(jnp.zeros(prob.shape), 60.*v[f'e_bias_{t}']))
        sd = np.sqrt(st['var'])
        start = np.r_[zero, xd[:-1]]                                  # own charge at group start
        at_plateau = xd >= full[None] - 1500.
        nb = np.zeros_like(at_plateau)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb |= np.roll(np.roll(at_plateau, dy, 1), dx, 2)
        use = np.broadcast_to(P['use'][None], d.shape)
        z = (d - m)/sd
        frac = (d - m)/np.maximum(np.abs(m), 50.)
        grp = np.arange(n)[:, None, None]*np.ones((1,) + prob.shape)
        rate = np.broadcast_to(np.abs(d[:1]), d.shape)
        if SPLIT:                                     # the quiet class by group and by rate
            for gname, gk in (('group 1', grp == 0), ('groups 2+', grp > 0)):
                for rlo, rhi in ((0, 1e3), (1e3, 5e3), (5e3, 1e9)):
                    k = use & (start < 2e4) & ~nb & gk & (rate >= rlo) & (rate < rhi)
                    key = (f'quiet, {gname}', f'rate {rlo/1e3:.0f}-{rhi/1e3:.0f}k')
                    c = tot.setdefault(key, [0., 0, []])
                    c[0] += float((z[k]**2).sum())
                    c[1] += int(k.sum())
                    c[2].append(frac[k])
        for lo, hi, own in OWN:
            for spill, sname in ((False, 'no neighbour full'), (True, 'neighbour full')):
                k = use & (start >= lo) & (start < hi) & (nb == spill)
                if k.sum() == 0:
                    continue
                key = (own, sname)
                c = tot.setdefault(key, [0., 0, []])
                c[0] += float((z[k]**2).sum())
                c[1] += int(k.sum())
                c[2].append(frac[k])
    total = sum(c[0] for c in tot.values())
    print(f"{'class':42s} {'n':>6s} {'chi2 share':>10s} {'chi2/obs':>9s} {'median miss':>12s}")
    for key, c in tot.items():
        f = np.concatenate(c[2])
        print(f'{key[0] + ", " + key[1]:42s} {c[1]:6d} {c[0]/total:10.3f} {c[0]/c[1]:9.0f} '
              f'{np.median(f):12.4f}', flush=True)


if __name__ == '__main__':
    main()
