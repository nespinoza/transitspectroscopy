"""Forward model of PRISM ramps (charge collection, exchange, blooming, read-out) for several
TSOs at once, fitted with NUTS (NumPyro); WASP-39 b depths as parameters of the same model.

For every pixel of the region (compact ramps of prism_reduce_ramps.py; one ring of neighbours),
the collected charge Q is integrated from the reset (Q = 0) in midpoint steps, as many per
group as needed for the brightest pixel to gain at most STEP_DN per step:

  dQ_p/dt = lambda_p (1 - s_p) + (1 - s_p) sum_off c_off lambda_(p-off) s_(p-off)
            + sum_(q neighbour) kappa_o(c) m_pq (Q_q - Q_p)/S

- s_p = clip(1 - (F_p - Q_p)/W, 0, 1): the collection of the pixel falls linearly to 0 over the
  last W of its well and Q stops at F_p (a logistic s lets a full pixel creep by ~W per group,
  against plateaus flat to ~10 DN in the data); a full pixel stops collecting its
  photocurrent and a share c_off = eta w_off of it is collected at offset off (rows
  +-SPILL_ROWS, columns +-SPILL_COLUMNS; eta in (0, 1), w on the simplex; the rest, 1 - eta, is
  not seen). F_p per pixel, W global.
- exchange (Hirata & Choi 2020): 8 neighbours, orientations h, v, d, kappa_o(c) = kappa_o0 +
  kappa_o1 c >= 0 (charge goes from the brighter pixel of a pair to the dimmer one; negative
  values are anti-diffusion, unstable), c the mean charge of the pair / S, m_pq the mean
  photocurrent of the pair.
- read-out: x = R_p(Q) + b_dp, R_p(Q) = Q (1 + a1_p u + a2_p u^2 + a3_p u^3), u = Q/U, b the
  bias residual of the superbias (per pixel and dataset).
- first read: group 0 lasts (1 + tau_d) group times after the reset (tau per exposure; in and
  out of transit share WASP-39 b's).
- lambda_dp per pixel and dataset (group time units). WASP-39 b in transit: lambda_out (1 -
  delta_bin), delta per 0.04 um bin (column wavelengths of the PRISM extraction), so that both
  states share every detector parameter and the depths are parameters of the model.
Likelihood: increments of the median ramps of each dataset (Kepler-51, TOI-3714, PH2, HATS-72,
WASP-39 b out of and in transit), all groups of every good pixel (also those of full pixels:
the plateau is predicted), Gaussian with read and photon noise of the medians plus a fraction
FLOOR of the model increment and ABS_FLOOR DN (bias, 1/f and
background residuals are not modelled below ~1 DN; medians of ~10^4 integrations reach
0.1 DN). Pixels outside 'use' (ring, CRDS-flagged and hot pixels and their neighbours) keep
their initial parameters and are not in the
likelihood. Initial values: CRDS linearity (a1, a2, F), first clean linearised increment (lambda),
kappa 0.001.
Steps: MAP (L-BFGS on the unconstrained potential), then NUTS from the MAP (diagonal mass
matrix). FLOOR is fixed: fitted per dataset, it grows to 3-15% of the increments and buys chi2
instead of a better fit (the depths are then unconstrained).
Comparison: CRDS linearity with the groups kept by wasp39_truncation.py, same columns.
  python prism_forward_model.py <ramps dir> <out prefix> [map steps (2000)] [warmup (300)]
      [samples (300)] [first column] [last column + 1]   (subarray columns; default all)
"""
import sys, json, time
from pathlib import Path
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import jax.flatten_util
from numpyro.infer import NUTS, MCMC, init_to_value
from numpyro.infer.util import initialize_model, constrain_fn
import optax
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prism_joint_model import load, ROWS, COLS, CRDS, RUNS, READ, GAIN  # noqa: E402

S, U, STEP_DN, ABS_FLOOR, FLOOR, SIGMA_A = 1e4, 6e4, 2500., 1., 1e-3, 0.2
SPILL_ROWS, SPILL_COLUMNS = 3, 1
SPILL = [(dy, dx) for dy in range(-SPILL_ROWS, SPILL_ROWS + 1)
         for dx in range(-SPILL_COLUMNS, SPILL_COLUMNS + 1) if (dy, dx) != (0, 0)]
NEIGHBOURS = [((0, -1), 0), ((0, 1), 0), ((-1, 0), 1), ((1, 0), 1),
              ((-1, -1), 2), ((-1, 1), 2), ((1, -1), 2), ((1, 1), 2)]
DATASETS = ('kepler51', 'toi3714', 'ph2', 'hats72', 'wasp39_out', 'wasp39_in')
RATES = ('kepler51', 'toi3714', 'ph2', 'hats72', 'wasp39_out')       # in transit: from out


def shift(a, dy, dx):
    """a[r - dy, c - dx] (zero outside): the value at offset (dy, dx) behind each pixel."""
    p = max(abs(dy), abs(dx))
    padded = jnp.pad(a, p)
    nr, nc = a.shape
    return padded[p - dy:p - dy + nr, p - dx:p - dx + nc]


def simulate(lam, a1, a2, a3, full, width, kappa, c, n_groups, n_sub, tau, charge=False):
    """Recorded counts (without bias) at the end of each group, (groups, rows, columns); with
    charge=True also the collected charge Q at the reads."""
    def rate(q):
        s = jnp.clip(1 - (full - q)/width, 0., 1.)
        incoming = sum(c[i]*shift(lam*s, dy, dx) for i, (dy, dx) in enumerate(SPILL))
        dq = lam*(1 - s) + (1 - s)*incoming
        for (dy, dx), o in NEIGHBOURS:
            q_n, lam_n = shift(q, -dy, -dx), shift(lam, -dy, -dx)
            charge = (q_n + q)/2/S
            dq = dq + (kappa[o, 0] + kappa[o, 1]*charge)*(lam + lam_n)/2*(q_n - q)/S
        return dq

    def group(q, dt):
        def step(q, _):
            q_mid = q + 0.5*dt*rate(q)                     # midpoint (RK2)
            return q + dt*rate(q_mid), None

        q, _ = jax.lax.scan(step, q, None, length=n_sub)
        u = q/U
        return q, (q*(1 + a1*u + a2*u**2 + a3*u**3), q)

    dts = jnp.full(n_groups, 1.0/n_sub).at[0].set((1 + tau)/n_sub)
    _, (x, q) = jax.lax.scan(group, jnp.zeros_like(lam), dts)
    return (x, q) if charge else x


def prepare(directory, col_range=None):
    ramps, counts, bad = load(directory)
    c0 = COLS[0] - 1
    if col_range is not None:                      # crop, keeping one ring column each side
        j0, j1 = col_range[0] - 1 - c0, col_range[1] + 1 - c0
        ramps = {t: x[:, :, j0:j1] for t, x in ramps.items()}
        bad = bad[:, j0:j1]
        c0 = col_range[0] - 1
    nr, nc = ramps['kepler51'].shape[1:]
    plateaus = []
    for t in ('wasp39', 'hats72', 'ph2'):
        x = ramps[t]
        inc = np.diff(np.concatenate([np.zeros((1, nr, nc)), x]), axis=0)
        plateaus.append(np.where((inc[-1] < 0.2*inc[0]) & (x[-1] > 45e3), x[-1], np.nan))
    with np.errstate(all='ignore'):
        full_rec = np.nanmedian(np.stack(plateaus), axis=0)
    full_rec = np.where(np.isfinite(full_rec), full_rec, np.nanmedian(full_rec))
    interior = np.zeros((nr, nc), bool)
    interior[1:-1, 1:-1] = True
    near_bad = np.zeros_like(bad)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            near_bad |= np.roll(np.roll(bad, dy, 0), dx, 1)
    use = interior & ~near_bad
    lin = fits.getdata(CRDS/'jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)
    r0 = ROWS[0] - 1
    lin = lin[:, 64 + r0:64 + r0 + nr, 1024 + c0:1024 + c0 + nc]
    crds = lambda x: sum(lin[k]*x**k for k in range(1, len(lin)))     # crds(0) = 0 (no c0)
    # group cut (CRDS, groups kept by wasp39_truncation.py, zero fixed), for comparison
    kept = np.load(RUNS/'prism/trunc_groups.npy')[r0:r0 + nr, c0:c0 + nc].astype(int)
    lam_cut = {}
    for state in ('wasp39_in', 'wasp39_out'):
        q = crds(ramps[state])
        t = np.arange(1, q.shape[0] + 1)[:, None, None]
        k_used = t <= np.maximum(kept, 1)[None]
        lam_cut[state] = (np.where(k_used, q*t, 0).sum(0)/np.where(k_used, t**2, 0).sum(0))
    # read-out from CRDS: x/Q - 1 = a1 u + a2 u^2 over 0-50 kDN (least squares per pixel)
    grid = np.linspace(2e3, 5e4, 25)[:, None, None]
    q = crds(np.broadcast_to(grid, (25, nr, nc)))
    u = q/U
    y = grid/q - 1
    A11, A12, A22 = (u**2).sum(0), (u**3).sum(0), (u**4).sum(0)
    b1, b2 = (u*y).sum(0), (u**2*y).sum(0)
    det = A11*A22 - A12**2
    a1 = (A22*b1 - A12*b2)/det
    a2 = (A11*b2 - A12*b1)/det
    full = crds(full_rec)
    lam = {}
    for t in RATES:
        x = ramps[t]
        inc = np.diff(np.concatenate([np.zeros((1, nr, nc)), crds(x)]), axis=0)
        # first clean increment: 1 (no bias residual) while low, else 0 (bias << rate); later
        # ones are inflated by blooming next to full pixels or lowered by non-linearity
        lam[t] = np.where(x[1] < 25e3, inc[1], inc[0])
    data = {}
    for t in DATASETS:
        x = ramps[t]
        d = np.diff(np.concatenate([np.zeros((1, nr, nc)), x]), axis=0)
        var = (2*READ**2 + np.maximum(d, 0)/GAIN)*np.pi/2/counts[t] + ABS_FLOOR**2
        data[t] = dict(d=d, var=var)
    spec = np.load(RUNS/'prism/spec_trunccrds_seg001.npz')
    wl = np.full(nc, np.nan)
    for j in range(nc):
        i = np.nonzero(spec['x'] == j + c0)[0]
        if len(i):
            wl[j] = spec['wavelengths'][i[0]]
    edges = np.round(np.arange(0.60, 2.0801, 0.04), 2)
    column_bin = np.where(np.isfinite(wl), np.clip(np.floor((wl - 0.60)/0.04 + 1e-9), 0,
                                                    len(edges) - 1), len(edges)).astype(int)
    return dict(ramps=ramps, counts=counts, use=use, a1=a1, a2=a2, full=full, lam_cut=lam_cut,
                full_rec=full_rec, lam=lam, data=data, wl=wl, edges=edges,
                column_bin=column_bin, r0=r0, c0=c0, shape=(nr, nc))


def build_model(P):
    use = P['use']
    idx = np.nonzero(use.ravel())[0]
    n_use, shape = len(idx), P['shape']
    n_bins = len(P['edges']) + 1
    lam0 = {t: jnp.asarray(P['lam'][t]) for t in RATES}
    lam_scale = {t: jnp.asarray(np.maximum(0.01*np.abs(P['lam'][t]), 2.0)).ravel()[idx]
                 for t in RATES}
    a1_0, a2_0 = jnp.asarray(P['a1']), jnp.asarray(P['a2'])
    full0 = jnp.asarray(P['full'])
    column_bin = jnp.asarray(P['column_bin'])
    use_j = jnp.asarray(use)
    obs = {t: (jnp.asarray(P['data'][t]['d']), jnp.asarray(P['data'][t]['var']))
           for t in DATASETS}

    n_sub = {t: int(np.clip(np.ceil(np.percentile(
        P['lam']['wasp39_out' if t == 'wasp39_in' else t][use], 99.5)/STEP_DN), 2, 20))
        for t in DATASETS}
    print('steps per group', n_sub, flush=True)

    def put(base, values):
        return base.ravel().at[idx].set(values).reshape(shape)

    def model(free_floor=False, expose=False):
        e1 = numpyro.sample('e_a1', dist.Normal(0, 1).expand([n_use]))
        e2 = numpyro.sample('e_a2', dist.Normal(0, 1).expand([n_use]))
        ef = numpyro.sample('e_full', dist.Normal(0, 1).expand([n_use]))
        a1 = put(a1_0, a1_0.ravel()[idx] + SIGMA_A*e1)
        a2 = put(a2_0, a2_0.ravel()[idx] + SIGMA_A*e2)
        e3 = numpyro.sample('e_a3', dist.Normal(0, 1).expand([n_use]))
        a3 = put(jnp.zeros(shape), SIGMA_A*e3)
        tau = numpyro.sample('tau', dist.TruncatedNormal(0., 0.1, low=-0.5, high=0.5)
                             .expand([len(RATES)]))
        full = put(full0, full0.ravel()[idx] + 3000.*ef)
        width = numpyro.sample('width', dist.LogNormal(np.log(1500.), 1.0))
        kappa = numpyro.sample('kappa', dist.HalfNormal(0.3).expand([3, 2]))
        eta = numpyro.sample('eta', dist.Uniform(0, 1))
        share = numpyro.sample('share', dist.Dirichlet(jnp.ones(len(SPILL))))
        c = numpyro.deterministic('c', eta*share)
        delta = numpyro.sample('delta', dist.Normal(0.02, 0.05).expand([n_bins]))
        lam = {}
        for t in RATES:
            e = numpyro.sample(f'e_lam_{t}', dist.Normal(0, 30).expand([n_use]))
            lam[t] = put(lam0[t], lam0[t].ravel()[idx] + lam_scale[t]*e)
        lam['wasp39_in'] = lam['wasp39_out']*(1 - delta[column_bin])[None, :]
        for t in DATASETS:
            d, var = obs[t]
            x = simulate(lam[t], a1, a2, a3, full, width, kappa, c, d.shape[0], n_sub[t],
                         tau[RATES.index('wasp39_out' if t == 'wasp39_in' else t)])
            bias = numpyro.sample(f'e_bias_{t}', dist.Normal(0, 1).expand([n_use]))
            bias = put(jnp.zeros(shape), 60.*bias)
            model_d = jnp.diff(jnp.concatenate([jnp.zeros((1,) + shape), x]), axis=0)
            model_d = model_d.at[0].add(bias)
            log_f = (numpyro.sample(f'log_floor_{t}', dist.Normal(np.log(1e-3), 1.0))
                     if free_floor else np.log(FLOOR))
            sigma = jnp.sqrt(var + (jnp.exp(log_f)*model_d)**2)
            if expose:
                numpyro.deterministic(f'model_{t}', model_d)
            m = jnp.broadcast_to(use_j, d.shape)
            numpyro.factor(f'like_{t}', jnp.where(
                m, dist.Normal(model_d, sigma).log_prob(d), 0.).sum())
            numpyro.deterministic(f'chi2_{t}', jnp.where(m, ((d - model_d)/sigma)**2, 0.).sum())

    return model, n_use


def depth_bins(delta, P, soss_depth, delta_std=None):
    """Per bin with columns in the region: the model depth, the group cut's (column sums,
    rows 10-20), SOSS; and the rms of model - SOSS and cut - SOSS over those bins."""
    rows = slice(10 - P['r0'], 21 - P['r0'])
    li, lo = P['lam_cut']['wasp39_in'], P['lam_cut']['wasp39_out']
    table, model_diff, cut_diff = [], [], []
    for i, e in enumerate(P['edges']):
        cols = P['column_bin'][1:-1] == i                  # region columns (no ring)
        if not cols.any():
            continue
        m = np.r_[False, cols, False]
        cut = 1 - li[rows][:, m].sum()/lo[rows][:, m].sum()
        soss = soss_depth.get(e, np.nan)
        row = dict(bin=float(e), columns=int(cols.sum()), model=1e6*float(delta[i]),
                   cut=1e6*float(cut), soss=1e6*float(soss))
        if delta_std is not None:
            row['model_std'] = 1e6*float(delta_std[i])
        table.append(row)
        if np.isfinite(soss):
            model_diff.append(row['model'] - row['soss'])
            cut_diff.append(row['cut'] - row['soss'])
    return dict(table=table, model_minus_soss_rms=float(np.std(model_diff)),
                model_minus_soss_mean=float(np.mean(model_diff)),
                cut_minus_soss_rms=float(np.std(cut_diff)),
                cut_minus_soss_mean=float(np.mean(cut_diff)))


def main():
    directory, prefix = sys.argv[1:3]
    map_steps = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    warmup = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    samples = int(sys.argv[5]) if len(sys.argv) > 5 else 300
    col_range = (int(sys.argv[6]), int(sys.argv[7])) if len(sys.argv) > 7 else None
    t0 = time.time()
    P = prepare(directory, col_range)
    model, n_use = build_model(P)
    soss = {o: np.load(RUNS/f'soss/spectrum_self_ld_order{o}.npz') for o in (1, 2)}
    soss_depth = {round(e, 2): d for o in (2, 1) for e, d in zip(soss[o]['edges'][:-1],
                                                                 soss[o]['depth'])}
    n_obs = {t: int(P['use'].sum())*P['data'][t]['d'].shape[0] for t in DATASETS}
    print(f'{n_use} pixels in the likelihood; observations {n_obs}; {time.time() - t0:.0f} s',
          flush=True)
    results = dict(settings=dict(S=S, U=U, STEP_DN=STEP_DN, FLOOR=FLOOR, SIGMA_A=SIGMA_A,
                                 ABS_FLOOR=ABS_FLOOR, SPILL=SPILL, map_steps=map_steps,
                                 warmup=warmup, samples=samples), n_obs=n_obs)

    def summary(values, label, delta_std=None):
        chi2 = {t: float(values[f'chi2_{t}'])/n_obs[t] for t in DATASETS}
        delta = np.asarray(values['delta'])
        entry = dict(chi2_per_obs=chi2, eta=float(values['eta']),
                     c=np.asarray(values['c']).tolist(),
                     kappa=np.asarray(values['kappa']).tolist(), width=float(values['width']),
                     tau=np.asarray(values['tau']).tolist(),
                     depths=depth_bins(delta, P, soss_depth, delta_std))
        dep = entry['depths']
        print(f'{label}: chi2/obs ' + ', '.join(f'{t} {v:.2f}' for t, v in chi2.items())
              + f"; eta {entry['eta']:.3f}; width {entry['width']:.0f}; tau "
              + str(np.round(entry['tau'], 3).tolist())
              + f"; model - SOSS rms {dep['model_minus_soss_rms']:.0f} (mean "
              f"{dep['model_minus_soss_mean']:.0f}), cut - SOSS rms "
              f"{dep['cut_minus_soss_rms']:.0f} (mean {dep['cut_minus_soss_mean']:.0f}); "
              f'{time.time() - t0:.0f} s', flush=True)
        for row in dep['table']:
            print('   ', {k: round(v) if k not in ('bin',) else v for k, v in row.items()},
                  flush=True)
        return entry

    # MAP: L-BFGS on the unconstrained potential; floors fixed, then free
    def lbfgs(free_floor, init, steps):
        info = initialize_model(jax.random.PRNGKey(0), model, model_kwargs=dict(
            free_floor=free_floor), init_strategy=init)
        flat, unravel = jax.flatten_util.ravel_pytree(info.param_info.z)
        fn = lambda f: info.potential_fn(unravel(f))
        value_and_grad = jax.value_and_grad(fn)
        solver = optax.lbfgs(linesearch=optax.scale_by_zoom_linesearch(
            max_linesearch_steps=8))
        opt_state = solver.init(flat)

        @jax.jit
        def step(flat, opt_state):
            value, grad = value_and_grad(flat)
            updates, opt_state = solver.update(grad, opt_state, flat, value=value, grad=grad,
                                               value_fn=fn)
            return optax.apply_updates(flat, updates), opt_state, value

        for i in range(steps):
            flat, opt_state, value = step(flat, opt_state)
            if i % 50 == 0 or i == steps - 1:
                print(f'MAP (floors {"free" if free_floor else "fixed"}) step {i}: -log '
                      f'posterior {float(value):.10g}; {time.time() - t0:.0f} s', flush=True)
        return constrain_fn(model, (), dict(free_floor=free_floor), unravel(flat))

    share0 = np.array([0.25 if (abs(dy), dx) == (1, 0) else 0.1 if abs(dy) == 1 else 0.1/14
                       for dy, dx in SPILL])             # mostly the rows above and below
    start = {'kappa': jnp.full((3, 2), 0.001), 'eta': 0.6, 'share': jnp.asarray(share0
                                                                               / share0.sum()),
             'width': 1500., 'tau': jnp.zeros(len(RATES)),
             'delta': jnp.full(len(P['edges']) + 1, 0.02)}
    start.update({k: jnp.zeros(n_use) for k in ['e_a1', 'e_a2', 'e_a3', 'e_full']
                  + [f'e_lam_{t}' for t in RATES] + [f'e_bias_{t}' for t in DATASETS]})
    map_values = lbfgs(False, init_to_value(values=start), map_steps)
    predictive = numpyro.infer.Predictive(model, posterior_samples={k: v[None] for k, v
                                                                     in map_values.items()},
                                          return_sites=[f'chi2_{t}' for t in DATASETS] + ['c'])
    det = {k: v[0] for k, v in predictive(jax.random.PRNGKey(1)).items()}
    results['map'] = summary({**map_values, **det}, 'MAP')
    np.savez_compressed(f'{prefix}_map.npz', **{k: np.asarray(v) for k, v in map_values.items()})
    json.dump(results, open(f'{prefix}.json', 'w'), indent=1)
    if warmup + samples == 0:
        return
    # NUTS from the MAP
    kernel = NUTS(model, init_strategy=init_to_value(values=map_values), target_accept_prob=0.8,
                  max_tree_depth=8)
    mcmc = MCMC(kernel, num_warmup=warmup, num_samples=samples, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(2), extra_fields=('num_steps', 'diverging'))
    post = mcmc.get_samples()
    extra = mcmc.get_extra_fields()
    delta = np.asarray(post['delta'])
    mean = {k: np.mean(np.asarray(v), axis=0) for k, v in post.items()}
    mean['c'] = mean['eta']*mean['share']
    results['nuts'] = summary(mean, 'NUTS posterior mean', delta.std(0))
    results['nuts']['delta_std'] = delta.std(0).tolist()
    results['nuts']['num_steps_mean'] = float(np.mean(extra['num_steps']))
    results['nuts']['divergences'] = int(np.sum(extra['diverging']))
    keep = ('delta', 'eta', 'share', 'kappa', 'width', 'tau')
    np.savez_compressed(f'{prefix}_nuts.npz', **{k: np.asarray(post[k]) for k in keep})
    json.dump(results, open(f'{prefix}.json', 'w'), indent=1)
    print(f'saved {prefix}; {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
