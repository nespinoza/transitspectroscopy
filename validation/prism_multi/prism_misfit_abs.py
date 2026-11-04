"""Misfit by charge state for any of the detector models, with robust measures: per class
(own charge at the start of the read: <20k, 20-40k, 40-50k, >50k; a 4-neighbour at its plateau
or not; quiet = own < 20k, no full neighbour, split into group 1 / groups 2+ and by rate),
the share of chi2, chi2/obs, median |whitened residual| and median |residual|/increment.
  python prism_misfit_abs.py <model> <fit npz> [first col (100)] [last col + 1 (113)]
model: static (prism_static_map.py; STATIC_* settings as fitted), full (prism_share_model.py),
reduced (prism_share_reduced.py), hook (prism_share_hook.py). Run from validation/ with the
same PRISM_* settings (and PRISM_SPLIT) as the fit.
"""
import sys
from pathlib import Path
import numpy as np
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M                                        # noqa: E402

OWN = ((0, 2e4, 'own < 20k'), (2e4, 4e4, 'own 20-40k'), (4e4, 5e4, 'own 40-50k'),
       (5e4, 1e9, 'own > 50k'))


def model_counts(kind, prob, v, i, t, n):
    if kind == 'static':
        return np.asarray(prob.recorded(v, prob.lam(v, t), n, v['tau'][i]))
    b, g, full, knee, bloom = prob.physical(v)
    return np.asarray(M.simulate(prob.lam(v, t), b, g, full, knee, bloom, n, prob.n_sub[t],
                                 v['tau'][i]))


def main():
    kind, fit = sys.argv[1:3]
    cols = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (100, 113)
    M.ROOM0 = 1e6
    P = M.prepare('runs/prism_multi', cols)
    if kind == 'static':
        import prism_static_map as S
        import json
        datasets = tuple(json.loads(str(np.load(fit)['datasets'])))
        prob = S.StaticProblem(P, datasets)
    elif kind == 'reduced':
        import prism_share_reduced as R
        datasets, prob = M.DATASETS, R.ReducedProblem(P, M.DATASETS)
    elif kind == 'hook':
        import prism_share_hook as H
        datasets, prob = M.DATASETS, H.HookProblem(P, M.DATASETS)
    else:
        datasets, prob = M.DATASETS, M.Problem(P, M.DATASETS)
    v = prob.unpack(jnp.asarray(np.load(fit)['theta']))
    tot = {}
    zero = np.zeros((1,) + prob.shape)
    for i, t in enumerate(datasets):
        st = P['states'][t]
        xd = st['x']
        n = len(xd)
        xm = model_counts(kind, prob, v, i, t, n)
        d = np.diff(np.r_[zero, xd], axis=0)
        m = np.diff(np.r_[zero, xm], axis=0)
        m[0] += np.asarray(prob.put(jnp.zeros(prob.shape), 60.*v[f'e_bias_{t}']))
        z = (d - m)/np.sqrt(st['var'])
        frac = (d - m)/np.maximum(np.abs(m), 50.)
        start = np.r_[zero, xd[:-1]]
        at_plateau = xd >= P['full'][None] - 1500.
        nb = np.zeros_like(at_plateau)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb |= np.roll(np.roll(at_plateau, dy, 1), dx, 2)
        use = np.broadcast_to(P['use'][None], d.shape)
        grp = np.arange(n)[:, None, None]*np.ones((1,) + prob.shape)
        rate = np.broadcast_to(np.abs(d[:1]), d.shape)
        classes = []
        for gname, gk in (('group 1', grp == 0), ('groups 2+', grp > 0)):
            for rlo, rhi in ((0, 1e3), (1e3, 5e3), (5e3, 1e9)):
                classes.append((f'quiet, {gname}, rate {rlo/1e3:.0f}-{rhi/1e3:.0f}k',
                                use & (start < 2e4) & ~nb & gk & (rate >= rlo) & (rate < rhi)))
        for lo, hi, own in OWN[1:]:
            classes.append((f'{own}, no neighbour full', use & (start >= lo) & (start < hi) & ~nb))
        for lo, hi, own in OWN:
            classes.append((f'{own}, neighbour full', use & (start >= lo) & (start < hi) & nb))
        for key, k in classes:
            c = tot.setdefault(key, [0., 0, [], []])
            c[0] += float((z[k]**2).sum())
            c[1] += int(k.sum())
            c[2].append(np.abs(z[k]))
            c[3].append(np.abs(frac[k]))
    total = sum(c[0] for c in tot.values())
    print(f"{'class':42s} {'n':>6s} {'chi2 share':>10s} {'chi2/obs':>9s} {'med |z|':>8s} "
          f"{'med |miss|':>10s}")
    for key, c in tot.items():
        if c[1]:
            print(f'{key:42s} {c[1]:6d} {c[0]/total:10.3f} {c[0]/c[1]:9.0f} '
                  f'{np.median(np.concatenate(c[2])):8.2f} {np.median(np.concatenate(c[3])):10.4f}',
                  flush=True)


if __name__ == '__main__':
    main()
