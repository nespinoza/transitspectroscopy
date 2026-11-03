"""The detector model reduced to its global physics, on a narrow window and one dataset of each
kind, for exploring the parameter space (multi-start fits now; nested sampling next).

Global (sampled / multi-started): sharing laws shared by every pixel, b_o = B0 exp(b_glob[o])
(3 orientations x u, u^2); refusal length L = L0_EXP exp(alpha); full well F = F_REF + 1000
full_z; spill split (4 logits) and halo (eta, L_row, L_col); with PRISM_GSHAPE, the global shape
shift of the CRDS non-linearity (stretch and shared terms). Fixed: per-pixel non-linearity at the
CRDS uniform-light limit (PRISM_GHOST_BASE=crds), per-pixel full-well offsets from the plateaus.
Nuisance (fitted with the globals here): per pixel and dataset light and bias, tau per dataset.
Settings from the PRISM_* environment (exp refusal and halo required).

  python prism_share_reduced.py multistart <out prefix> <n starts> <iterations> [seed (0)]
      [first col (105)] [last col + 1 (108)]
  python prism_share_reduced.py fit <out prefix> <start npz> <iterations> [first col (105)]
      [last col + 1 (108)]
Run from validation/. multistart saves <prefix>_s<seed+k>.npz (theta, start, chi2 per dataset,
globals); fit (every dataset, globals and tau by name from a multistart solution) saves
<prefix>.npz (the start npz can also be an earlier fit solution, to resume it, or a fit without
the per-pixel terms (REDUCED_PIXEL=1) or b_high (PRISM_SHARE_POW), which start at zero).
"""
import sys, os, json, time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault('PRISM_DATASETS', 'all')
os.environ.setdefault('PRISM_GHOST_BASE', 'crds')
os.environ.setdefault('PRISM_NGHOST', '6')
os.environ.setdefault('PRISM_REFUSAL', 'exp')
os.environ.setdefault('PRISM_HALO', '1')
import prism_share_model as M                                        # noqa: E402

SUBSET = ('wd0145', 'kepler167', 'trappist1a', 'teegarden', 'wasp103', 'toi4010', 'wasp39',
          'hats72')
SAVED_GLOBALS = [('b_glob', (3, 2)), ('full_z', ()), ('alpha', ()), ('bloom_logit', (4,)),
                 ('halo', (3,))]                         # as in the multistart solutions
GLOBALS = SAVED_GLOBALS + ([('g_shape', (1 + M.G_SHAPE,))] if M.G_SHAPE else []) + (
    [('b_high', (3,))] if M.SHARE_POW else [])     # u^SHARE_POW sharing term, b = B0 exp(b_high)
# REDUCED_PIXEL=1: per-pixel freedom where the data can pin it, sharing kept global: each pixel's
# non-linearity (e_g, around CRDS and the global shape) and full well (e_dfull, around its plateau)
PIXEL = os.environ.get('REDUCED_PIXEL', '0') == '1'


class ReducedProblem(M.Problem):
    """Problem with global sharing, fixed CRDS ghost and plateau full wells."""

    def __init__(self, P, datasets):
        super().__init__(P, datasets)
        n = self.n
        pixel = [('e_g', (M.N_GHOST, n)), ('e_dfull', (n,))] if PIXEL else []
        self.sizes = GLOBALS + pixel + [('tau', (len(datasets),))] + [
            (f'e_{k}_{t}', (n,)) for t in datasets for k in ('lam', 'bias')]
        self.n_par = int(sum(np.prod(s) for _, s in self.sizes))
        self.offsets = dict(zip([name for name, _ in self.sizes],
                                zip(np.cumsum([0] + [int(np.prod(s)) for _, s in self.sizes]),
                                    [int(np.prod(s)) for _, s in self.sizes])))
        plateau = P['full'].ravel()[self.idx]
        self.full_offset = jnp.asarray(plateau - np.median(plateau))     # per-pixel, fixed
        self.n_global = sum(int(np.prod(s)) for _, s in GLOBALS)
        print(f'reduced: {self.n_global} global parameters, {self.n_par} in all', flush=True)

    def unpack(self, theta):
        out, i = {}, 0
        for name, s in self.sizes:
            k = int(np.prod(s))
            out[name] = theta[i:i + k].reshape(s)
            i += k
        n = self.n
        out['b_log'] = jnp.broadcast_to(out['b_glob'][:, :, None], (3, 2, n))
        if not PIXEL:
            out['e_g'] = jnp.zeros((M.N_GHOST, n))
        out['e_full'] = self.full_offset/600. + (out['e_dfull'] if PIXEL else 0.)
        out['z_on'] = out['beta'] = jnp.zeros(())
        return out

    def physical(self, v):
        b, g, full, knee, bloom = super().physical(v)
        if M.SHARE_POW:
            high = jnp.stack([self.put(jnp.zeros(self.shape), M.B0*jnp.exp(v['b_high'][o])
                                       *jnp.ones(self.n)) for o in range(3)])
            b = jnp.concatenate([b, high[:, None]], axis=1)
        return b, g, full, knee, bloom

    def prior(self, v):
        prior = [v['tau']/0.1] + [v[f'e_lam_{t}']/30 for t in self.datasets] + [
            v[f'e_bias_{t}'] for t in self.datasets]
        prior += [v['b_glob'].ravel()/3, jnp.atleast_1d(v['full_z'])/3,
                  jnp.atleast_1d(v['alpha'])/2, v['bloom_logit']/2,
                  v['halo']/jnp.array([3., 1., 1.])]
        if M.G_SHAPE:
            prior += [M.g_shape_prior(v['g_shape'])]
        if M.SHARE_POW:
            prior += [v['b_high']/3]
        if PIXEL:                 # e_g ~ N(0, 1) (GHOST_SCALE per term); full well N(0, 300 DN)
            prior += [v['e_g'].ravel(), v['e_dfull']/0.5,
                      M.BARRIER*jax.nn.relu(jnp.abs(v['e_g'].ravel()) - 50.)]
        return jnp.concatenate(prior)


def random_globals(rng):
    """A start drawn over the physically plausible range of each global."""
    return dict(b_glob=rng.uniform(-3, 4, (3, 2)), full_z=rng.normal(0, 1),
                alpha=rng.uniform(np.log(0.3), np.log(3.)), bloom_logit=rng.normal(0, 1.5, 4),
                halo=np.r_[rng.uniform(-7, -1), rng.uniform(np.log(0.1), np.log(2.), 2)])


def globals_summary(prob, theta):
    v = prob.unpack(theta)
    b, g, full, knee, bloom = prob.physical(v)
    shape = ({'g_shape': np.asarray(v['g_shape']).round(4).tolist()} if M.G_SHAPE else {})
    if M.SHARE_POW:
        shape['b_high'] = np.asarray(v['b_high']).round(3).tolist()
    return dict(**shape, b_glob=np.asarray(v['b_glob']).round(3).tolist(), L=float(knee[0]),
                full=float(M.F_REF + 1000*v['full_z']),
                split=np.asarray(bloom[:5]).round(3).tolist(),
                halo=np.asarray(bloom[5:]).round(3).tolist())


def fit_all(prefix, start_npz, iterations, cols):
    """Every dataset, from the globals (and tau by name) of a SUBSET solution."""
    t0 = time.time()
    P = M.prepare('runs/prism_multi', cols)
    prob = ReducedProblem(P, M.DATASETS)
    d = np.load(start_npz)
    added = {'e_g': np.zeros((M.N_GHOST, prob.n)), 'e_dfull': np.zeros(prob.n),
             'b_high': np.zeros(3)}                  # terms an earlier fit may lack (start values)
    layouts = [[x for x in prob.sizes if x[0] not in skip]
               for skip in (('b_high',), ('e_g', 'e_dfull'), ('b_high', 'e_g', 'e_dfull'))]
    layouts = [lay for lay in layouts if len(lay) < len(prob.sizes)
               and sum(int(np.prod(sz)) for _, sz in lay) == d['theta'].size]
    if layouts:                                  # an all-dataset fit without some of the terms
        old, i = {}, 0
        for name, sz in layouts[0]:
            old[name] = d['theta'][i:i + int(np.prod(sz))].reshape(sz)
            i += int(np.prod(sz))
        old.update({k: x for k, x in added.items()
                    if k in dict(prob.sizes) and k not in old})
        theta = M.levenberg_marquardt(prob, prob.pack({k: jnp.asarray(x) for k, x in old.items()}),
                                      iterations, t0, 'all datasets',
                                      checkpoint=f'{prefix}_ckpt.npz')
        return finish(prob, theta, prefix)
    if d['theta'].size == prob.n_par:                    # resume an earlier fit_all
        theta = M.levenberg_marquardt(prob, jnp.asarray(d['theta']), iterations, t0,
                                      'all datasets', checkpoint=f'{prefix}_ckpt.npz')
        return finish(prob, theta, prefix)
    sizes = SAVED_GLOBALS + [('tau', (len(SUBSET),))]
    old, i = {}, 0
    for name, sz in sizes:
        old[name] = d['theta'][i:i + int(np.prod(sz))].reshape(sz)
        i += int(np.prod(sz))
    start = {name: old[name] for name, _ in SAVED_GLOBALS}
    if M.G_SHAPE:
        start['g_shape'] = np.zeros(1 + M.G_SHAPE)       # from the CRDS shape
    start['tau'] = np.array([old['tau'][SUBSET.index(t)] if t in SUBSET else 0.
                             for t in M.DATASETS])
    start.update({f'e_{q}_{t}': np.zeros(prob.n) for q in ('lam', 'bias') for t in M.DATASETS})
    theta = M.levenberg_marquardt(prob, prob.pack({key: jnp.asarray(x)
                                                   for key, x in start.items()}),
                                  iterations, t0, 'all datasets',
                                  checkpoint=f'{prefix}_ckpt.npz')
    finish(prob, theta, prefix)


def finish(prob, theta, prefix):
    """chi2 per dataset and globals of a fit_all solution, saved to <prefix>.npz."""
    parts = {key: np.asarray(x) for key, x in prob.residuals(theta, split=True).items()}
    chi2 = {t: float(parts[t] @ parts[t])/parts[t].size for t in M.DATASETS}
    total = float(sum(parts[key] @ parts[key] for key in parts))
    summary = globals_summary(prob, theta)
    print(f'chi2 + prior {total:.4g}; chi2/obs {chi2}; {summary}', flush=True)
    np.savez(f'{prefix}.npz', theta=np.asarray(theta), total=total, chi2=json.dumps(chi2),
             summary=json.dumps(summary))
    print('saved', f'{prefix}.npz', flush=True)


def main():
    mode, prefix = sys.argv[1:3]
    M.ROOM0, M.Q_ON_FIX = 1e6, None
    if mode == 'fit':
        cols = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (105, 108)
        fit_all(prefix, sys.argv[3], int(sys.argv[4]), cols)
        return
    n_starts, iterations = int(sys.argv[3]), int(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    cols = (int(sys.argv[6]), int(sys.argv[7])) if len(sys.argv) > 7 else (105, 108)
    P = M.prepare('runs/prism_multi', cols)
    prob = ReducedProblem(P, SUBSET)
    n_obs = {t: int(prob.obs[t][0].size) for t in SUBSET}
    for k in range(n_starts):
        t0 = time.time()
        rng = np.random.default_rng(seed + k)
        start = {'tau': np.zeros(len(SUBSET)), **random_globals(rng)}
        if M.G_SHAPE:
            start['g_shape'] = np.zeros(1 + M.G_SHAPE)
        start.update({f'e_{q}_{t}': np.zeros(prob.n) for q in ('lam', 'bias') for t in SUBSET})
        theta0 = prob.pack({key: jnp.asarray(x) for key, x in start.items()})
        theta = M.levenberg_marquardt(prob, theta0, iterations, t0, f'start {seed + k}')
        parts = {key: np.asarray(x) for key, x in prob.residuals(theta, split=True).items()}
        chi2 = {t: float(parts[t] @ parts[t])/n_obs[t] for t in SUBSET}
        total = float(sum(parts[key] @ parts[key] for key in parts))
        summary = globals_summary(prob, theta)
        print(f'start {seed + k}: chi2 + prior {total:.4g}; {summary}; {time.time() - t0:.0f} s',
              flush=True)
        np.savez(f'{prefix}_s{seed + k}.npz', theta=np.asarray(theta), theta0=np.asarray(theta0),
                 total=total, chi2=json.dumps(chi2), summary=json.dumps(summary),
                 start=json.dumps(globals_summary(prob, theta0)))


if __name__ == '__main__':
    main()
