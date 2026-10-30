"""Simple forward model of PRISM ramps fitted to out-of-transit data only: per-pixel sharing of
the photocurrent with the neighbours plus a fraction of it that is never recorded.

For every pixel p of the region (compact ramps of prism_reduce_ramps.py; one ring of
neighbours, not in the likelihood) the recorded charge Q (DN) is integrated from the reset in
midpoint steps (at most STEP_DN per step for the brightest pixel):

  dQ_p/dt = (1 - s_p) [lambda_p (1 - T_p) + B_p] + sum_(q h-neighbour) f_h,q L_q/2
            + sum_(q v-neighbour) f_v,q L_q/2 + sum_(q d-neighbour) f_d,q L_q/4,
  L_q = (1 - s_q) lambda_q

- full well: s_p = clip(1 - (F_p - Q_p)/W, 0, 1) (F_p per pixel, W global); a full pixel
  collects none of what reaches it. What it cannot hold, s_p (lambda_p + B_p), is split
  (one global simplex): w_(row-1) to row - 1, w_(row+1) to row + 1, w_h/2 to each
  horizontal and w_d/4 to each diagonal neighbour, w_lost never recorded. B_p is what reaches
  p from its full neighbours; a full neighbour passes it on (fixed-point, BLOOM_ITER rounds),
  so charge can cascade over two rows.

- f_o,p = b_o1,p u_p + b_o2,p u_p^2 >= 0 (o = h, v, d; u = Q_p/U): the fraction of the pixel's
  (not blocked) photocurrent collected by its two horizontal, two vertical or four diagonal neighbours
  (shared equally), growing with the pixel's own charge. A constant part is not identifiable
  (the lambda map absorbs it), so the fractions vanish at Q = 0.
- f_g,p = clip(g1 u + g2 u^2 + g3 u^3, 0, 1): the fraction never recorded ("ghost"), per pixel
  (initial: CRDS linearity, 1 - 1/crds'(Q)). For the mean ramps a lost fraction and a read-out
  non-linearity are the same thing (both give x(lambda t) of one pixel), so there is no
  separate read-out curve.
- T_p = f_h + f_v + f_d + f_g; where T_p > 1 all fractions are divided by T_p (nothing stays).
- recorded counts x = Q + b_dp (bias residual per pixel and dataset); group 0 lasts
  (1 + tau_d) group times.
Charge is conserved by the sharing terms; only f_g and w_lost remove it.
Data: median ramps of the out-of-transit blocks (OOT) of Kepler-51, TOI-3714, PH2 (two
exposures), WASP-39 b and HATS-72. Likelihood: increments of all groups (x_0 for group 0),
Gaussian with the empirical covariance of each pixel's increments over the blocks (variance and
lag-1 covariance of consecutive-block differences, 5-sigma clipped, times (pi/2)/blocks for the
median): read, photon, reset and jitter noise as measured, no floor.
Fit: Levenberg-Marquardt on the whitened residuals and the Gaussian priors (exact Jacobian,
forward mode; L-BFGS stalls on this steep, badly conditioned chi2).
After the fit: WASP-39 b in transit (flat bottom) with every detector parameter fixed, only
lambda and bias free per pixel; depth per bin = 1 - sum lambda_in/sum lambda_out.
  python prism_share_model.py <ramps dir> <out prefix> [iterations (60)] [first column]
      [last column + 1]   (subarray columns; default all)
"""
import sys, json, time, glob
from pathlib import Path
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prism_joint_model import ROWS, COLS, CRDS, RUNS                  # noqa: E402
from prism_forward_model import shift, depth_bins                     # noqa: E402

U, STEP_DN, CLIP, B0, BLOOM_ITER = 6e4, 2500., 5., 0.01, 3
BLOOM0 = np.array([0.25, 0.25, 0.05, 0.05, 0.4])         # row - 1, row + 1, h, d, lost
NEIGHBOURS = [((0, -1), 0, 0.5), ((0, 1), 0, 0.5), ((-1, 0), 1, 0.5), ((1, 0), 1, 0.5),
              ((-1, -1), 2, 0.25), ((-1, 1), 2, 0.25), ((1, -1), 2, 0.25), ((1, 1), 2, 0.25)]
# out-of-transit integrations (first_int of the blocks) per dataset: file pattern, ranges
OOT = {'kepler51': ('kepler51_04101', [(500, 4800), (10300, 10700)]),
       'toi3714': ('toi3714_04101', [(500, 5500), (11000, 16700)]),
       'ph2a': ('ph2_04101', [(500, 13000)]),
       'ph2b': ('ph2_04102', [(14800, 20000)]),
       'wasp39': ('wasp39_04101', [(500, 8200), (15900, 21500)]),
       'hats72': ('hats72_04101', [(500, 7400), (19400, 23600)])}
IN_TRANSIT = ('wasp39_04101', [(11240, 14240)])          # flat bottom, for the depths only
DATASETS = tuple(OOT)


def load_state(directory, pattern, ranges):
    """Median ramp of the blocks in ranges (groups, rows, columns; region plus one ring), its
    empirical increment variance and lag-1 covariance (for the median), block count, mask."""
    files = sorted(f for f in glob.glob(f'{directory}/ramps_{pattern}_*.npz') if '.part' not in f)
    blocks, mask = [], []
    for f in files:
        a = np.load(f)
        r0, c0 = ROWS[0] - int(a['rows'][0]), COLS[0] - int(a['cols'][0])
        first, block = a['first_int'], int(a['block'])
        use = np.any([(first >= lo) & (first + block <= hi) for lo, hi in ranges], axis=0)
        if use.any():
            blocks.append(a['ramps'][use][:, :, r0 - 1:r0 + ROWS[1] - ROWS[0] + 1,
                                          c0 - 1:c0 + COLS[1] - COLS[0] + 1].astype(float))
        mask.append(a['mask_dq'][r0 - 1:r0 + ROWS[1] - ROWS[0] + 1,
                                 c0 - 1:c0 + COLS[1] - COLS[0] + 1] != 0)
    blocks = np.concatenate(blocks)
    d = np.diff(np.concatenate([np.zeros((len(blocks), 1) + blocks.shape[2:]), blocks], 1), axis=1)
    pair = (d[1:] - d[:-1])/np.sqrt(2)                       # consecutive blocks: no trends
    med = np.median(pair, axis=0)
    mad = 1.4826*np.median(np.abs(pair - med), axis=0)
    good = np.abs(pair - med) < CLIP*np.maximum(mad, 1e-3)
    n = good.sum(0)
    var = np.where(good, pair**2, 0).sum(0)/n
    g2 = good[:, 1:] & good[:, :-1]
    cov = np.where(g2, pair[:, 1:]*pair[:, :-1], 0).sum(0)/g2.sum(0)
    m = len(blocks)
    return dict(x=np.median(blocks, axis=0), var=var*np.pi/2/m, cov=cov*np.pi/2/m, blocks=m,
                mask=np.any(mask, axis=0))


def whitening(var, cov):
    """Per pixel inverse Cholesky factor of the tridiagonal covariance of the increments,
    (rows, columns, groups, groups); lag-1 correlations clipped to +-0.45 (positive definite)."""
    g = var.shape[0]
    rho = np.clip(cov/np.sqrt(var[1:]*var[:-1]), -0.45, 0.45)
    C = np.zeros(var.shape[1:] + (g, g))
    for k in range(g):
        C[..., k, k] = var[k]
    for k in range(g - 1):
        C[..., k, k + 1] = C[..., k + 1, k] = rho[k]*np.sqrt(var[k]*var[k + 1])
    return np.linalg.inv(np.linalg.cholesky(C))


def prepare(directory, col_range=None):
    states = {t: load_state(directory, p, r) for t, (p, r) in OOT.items()}
    states['wasp39_in'] = load_state(directory, *IN_TRANSIT)
    c0 = COLS[0] - 1
    if col_range is not None:                      # crop, keeping one ring column each side
        j0, j1 = col_range[0] - 1 - c0, col_range[1] + 1 - c0
        for s in states.values():
            for k in ('x', 'var', 'cov'):
                s[k] = s[k][..., j0:j1]
            s['mask'] = s['mask'][:, j0:j1]
        c0 = col_range[0] - 1
    nr, nc = states['kepler51']['x'].shape[1:]
    x_k = states['kepler51']['x']
    bad = np.any([s['mask'] for s in states.values()], axis=0) | (np.abs(2*x_k[0] - x_k[1]) > 500)
    interior = np.zeros((nr, nc), bool)
    interior[1:-1, 1:-1] = True
    near_bad = np.zeros_like(bad)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            near_bad |= np.roll(np.roll(bad, dy, 0), dx, 1)
    use = interior & ~near_bad
    plateaus = []
    for t in ('wasp39', 'hats72', 'ph2a', 'ph2b'):
        x = states[t]['x']
        inc = np.diff(np.concatenate([np.zeros((1, nr, nc)), x]), axis=0)
        plateaus.append(np.where((inc[-1] < 0.2*inc[0]) & (x[-1] > 45e3), x[-1], np.nan))
    with np.errstate(all='ignore'):
        full = np.nanmedian(np.stack(plateaus), axis=0)
    full = np.where(np.isfinite(full), full, np.nanmedian(full))
    lin = fits.getdata(CRDS/'jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)
    r0 = ROWS[0] - 1
    lin = lin[:, 64 + r0:64 + r0 + nr, 1024 + c0:1024 + c0 + nc]
    crds = lambda x: sum(lin[k]*x**k for k in range(1, len(lin)))     # no c0 (crds(0) = 0)
    dcrds = lambda x: sum(k*lin[k]*x**(k - 1) for k in range(1, len(lin)))
    # ghost from CRDS: 1 - 1/crds'(Q) = g1 u + g2 u^2 + g3 u^3 over 0-45 kDN (least squares)
    grid = np.linspace(1e3, 4.5e4, 30)[:, None, None]
    y = 1 - 1/dcrds(np.broadcast_to(grid, (30, nr, nc)))
    u = np.broadcast_to(grid/U, y.shape)
    A = np.stack([u, u**2, u**3], -1)                                  # (30, r, c, 3)
    ghost = np.zeros((nr, nc, 3))
    for i in range(nr):
        for j in range(nc):
            ghost[i, j] = np.linalg.lstsq(A[:, i, j], y[:, i, j], rcond=None)[0]
    lam = {}
    for t in DATASETS:
        x = states[t]['x']
        inc = np.diff(np.concatenate([np.zeros((1, nr, nc)), crds(x)]), axis=0)
        lam[t] = np.where(x[1] < 25e3, inc[1], inc[0])     # first clean linearised increment
    white = {t: whitening(s['var'], s['cov']) for t, s in states.items()}
    spec = np.load(RUNS/'prism/spec_trunccrds_seg001.npz')
    wl = np.full(nc, np.nan)
    for j in range(nc):
        i = np.nonzero(spec['x'] == j + c0)[0]
        if len(i):
            wl[j] = spec['wavelengths'][i[0]]
    edges = np.round(np.arange(0.60, 2.0801, 0.04), 2)
    column_bin = np.where(np.isfinite(wl), np.clip(np.floor((wl - 0.60)/0.04 + 1e-9), 0,
                                                    len(edges) - 1), len(edges)).astype(int)
    # group cut (CRDS, groups kept by wasp39_truncation.py, zero fixed), for comparison
    kept = np.load(RUNS/'prism/trunc_groups.npy')[r0:r0 + nr, c0:c0 + nc].astype(int)
    lam_cut = {}
    for t, state in (('wasp39_in', 'wasp39_in'), ('wasp39_out', 'wasp39')):
        q = crds(states[state]['x'])
        tt = np.arange(1, q.shape[0] + 1)[:, None, None]
        k_used = tt <= np.maximum(kept, 1)[None]
        lam_cut[t] = np.where(k_used, q*tt, 0).sum(0)/np.where(k_used, tt**2, 0).sum(0)
    return dict(states=states, use=use, full=full, ghost=ghost, lam=lam, white=white,
                wl=wl, edges=edges, column_bin=column_bin, lam_cut=lam_cut, r0=r0, c0=c0,
                shape=(nr, nc))


def simulate(lam, b, g, full, width, bloom, n_groups, n_sub, tau):
    """Recorded counts (without bias) at the end of each group (groups, rows, columns).
    b (3, 2, rows, columns): sharing coefficients per orientation; g (3, rows, columns);
    bloom (5,): w_(row-1), w_(row+1), w_h, w_d, w_lost."""
    spill = [((-1, 0), bloom[0]), ((1, 0), bloom[1])]           # offset (dy, dx) of target
    spill += [((0, dx), bloom[2]/2) for dx in (-1, 1)]
    spill += [((dy, dx), bloom[3]/4) for dy in (-1, 1) for dx in (-1, 1)]

    def rate(q):
        u = q/U
        s = jnp.clip(1 - (full - q)/width, 0., 1.)
        incoming = jnp.zeros_like(q)
        for _ in range(BLOOM_ITER):
            blocked = s*(lam + incoming)
            incoming = sum(w*shift(blocked, dy, dx) for (dy, dx), w in spill)
        f_g = jnp.clip(g[0]*u + g[1]*u**2 + g[2]*u**3, 0., 1.)
        f = [jnp.maximum(b[o, 0]*u + b[o, 1]*u**2, 0.) for o in range(3)]
        total = f[0] + f[1] + f[2] + f_g
        norm = jnp.maximum(total, 1.)
        own = (1 - s)*lam
        dq = own*(1 - total/norm) + (1 - s)*incoming
        for (dy, dx), o, w in NEIGHBOURS:
            dq = dq + w*shift(f[o]/norm*own, dy, dx)       # from the neighbour at -(dy, dx)
        return dq

    def group(q, dt):
        def step(q, _):
            q_mid = q + 0.5*dt*rate(q)
            return q + dt*rate(q_mid), None

        q, _ = jax.lax.scan(step, q, None, length=n_sub)
        return q, q

    dts = jnp.full(n_groups, 1.0/n_sub).at[0].set((1 + tau)/n_sub)
    _, x = jax.lax.scan(group, jnp.zeros_like(lam), dts)
    return x


class Problem:
    """Whitened residuals of a set of datasets (use pixels, all groups) and of the priors, as
    a function of one parameter vector. Parameters (n = pixels in the likelihood):
    b_log (3, 2, n): b = B0 exp(b_log), prior b_log ~ N(0, 1.5); bloom_logit (4,): softmax of
    (logits + log BLOOM0[:4], log BLOOM0[4]), prior N(0, 2); e_g (3, n): g = CRDS ghost +
    0.2 e_g; e_full (n): F + 3000 e_full; log_width: N(log 1500, 1); tau (datasets): N(0, 0.1);
    per dataset e_lam (n): lambda_0 (1 + 0.01 e_lam), N(0, 30); e_bias (n): 60 e_bias, N(0, 1).
    With detector (a dict of the first five), only tau, e_lam and e_bias are free."""

    def __init__(self, P, datasets, detector=None):
        self.P, self.datasets, self.detector = P, datasets, detector
        use = P['use']
        self.idx = np.nonzero(use.ravel())[0]
        n, shape = len(self.idx), P['shape']
        self.n, self.shape = n, shape
        self.lam_key = {t: 'wasp39' if t == 'wasp39_in' else t for t in datasets}
        self.obs = {}
        for t in datasets:
            x = P['states'][t]['x']
            d = np.diff(np.concatenate([np.zeros((1,) + shape), x]), axis=0)
            white = P['white'][t].reshape(-1, *P['white'][t].shape[2:])[self.idx]
            self.obs[t] = (jnp.asarray(d.reshape(len(d), -1)[:, self.idx]), jnp.asarray(white))
        self.lam0 = {t: jnp.asarray(P['lam'][self.lam_key[t]]) for t in datasets}
        self.n_sub = {t: int(np.clip(np.ceil(np.percentile(P['lam'][self.lam_key[t]][use], 99.5)
                                             / STEP_DN), 2, 20)) for t in datasets}
        self.ghost0 = jnp.asarray(np.moveaxis(P['ghost'], -1, 0))
        self.full0 = jnp.asarray(P['full'])
        sizes = [] if detector else [('b_log', (3, 2, n)), ('e_g', (3, n)), ('e_full', (n,)),
                                     ('log_width', ()), ('bloom_logit', (4,))]
        sizes += [('tau', (len(datasets),))]
        sizes += [(f'e_{k}_{t}', (n,)) for t in datasets for k in ('lam', 'bias')]
        self.sizes = sizes
        self.n_par = int(sum(np.prod(s) for _, s in sizes))
        print('steps per group', self.n_sub, f'; {self.n_par} parameters', flush=True)

    def unpack(self, theta):
        out, i = {}, 0
        for name, s in self.sizes:
            k = int(np.prod(s))
            out[name] = theta[i:i + k].reshape(s)
            i += k
        if self.detector:
            out.update(self.detector)
        return out

    def pack(self, values):
        return jnp.concatenate([jnp.ravel(jnp.asarray(values[name])) for name, _ in self.sizes])

    def put(self, base, values):
        return base.ravel().at[self.idx].set(values).reshape(self.shape)

    def physical(self, v):
        b = jnp.zeros((3, 2) + self.shape).reshape(3, 2, -1).at[..., self.idx].set(
            B0*jnp.exp(v['b_log'])).reshape((3, 2) + self.shape)
        g = jnp.stack([self.put(self.ghost0[k], self.ghost0[k].ravel()[self.idx]
                                + 0.2*v['e_g'][k]) for k in range(3)])
        full = self.put(self.full0, self.full0.ravel()[self.idx] + 3000.*v['e_full'])
        bloom = jax.nn.softmax(jnp.concatenate([v['bloom_logit'], jnp.zeros(1)])
                               + jnp.log(BLOOM0))
        return b, g, full, jnp.exp(v['log_width']), bloom

    def lam(self, v, t):
        l0 = self.lam0[t]
        return self.put(l0, l0.ravel()[self.idx]*(1 + 0.01*v[f'e_lam_{t}']))

    def residuals(self, theta, split=False):
        v = self.unpack(theta)
        b, g, full, width, bloom = self.physical(v)
        parts = {}
        for i, t in enumerate(self.datasets):
            d, white = self.obs[t]
            x = simulate(self.lam(v, t), b, g, full, width, bloom, d.shape[0], self.n_sub[t],
                         v['tau'][i])
            m = jnp.diff(jnp.concatenate([jnp.zeros((1,) + self.shape), x]), axis=0)
            m = m.reshape(len(m), -1)[:, self.idx].at[0].add(60.*v[f'e_bias_{t}'])
            parts[t] = jnp.einsum('pkl,lp->kp', white, d - m).ravel()   # (groups, pixels)
        prior = [v['tau']/0.1] + [v[f'e_lam_{t}']/30 for t in self.datasets] + [
            v[f'e_bias_{t}'] for t in self.datasets]
        if not self.detector:
            prior += [v['b_log'].ravel()/1.5, v['bloom_logit']/2, v['e_g'].ravel(), v['e_full'],
                      jnp.atleast_1d(v['log_width'] - np.log(1500.))]
        parts['prior'] = jnp.concatenate(prior)
        return parts if split else jnp.concatenate(list(parts.values()))


def levenberg_marquardt(problem, theta, iterations, t0, label):
    """Damped Gauss-Newton on the whitened residuals; exact Jacobian (forward mode)."""
    res = jax.jit(problem.residuals)
    jac = jax.jit(jax.jacfwd(problem.residuals))
    r = res(theta)
    cost, mu = float(r @ r), 1e-3
    for it in range(iterations):
        J = np.asarray(jac(theta))
        r = np.asarray(r)
        A, grad = J.T @ J, J.T @ r
        D = np.maximum(np.diag(A), 1e-12)
        for _ in range(20):
            step = -np.linalg.solve(A + mu*np.diag(D), grad)
            r_new = res(theta + step)
            new = float(r_new @ r_new)
            if np.isfinite(new) and new < cost:
                theta, r, mu = theta + step, r_new, max(mu/3, 1e-9)
                break
            mu *= 4
        else:
            print(f'{label}: no improving step at iteration {it}', flush=True)
            break
        rel = (cost - new)/cost
        cost = new
        print(f'{label} iteration {it}: chi2 + prior {cost:.8g} (-{rel:.2e}), mu {mu:.1e}; '
              f'{time.time() - t0:.0f} s', flush=True)
        if rel < 1e-6:
            break
    return theta


def main():
    directory, prefix = sys.argv[1:3]
    iterations = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    col_range = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else None
    t0 = time.time()
    P = prepare(directory, col_range)
    use = P['use']
    n_obs = {t: int(use.sum())*P['states'][t]['x'].shape[0] for t in P['states']}
    print(f'{int(use.sum())} pixels; observations {n_obs}; blocks '
          f"{ {t: s['blocks'] for t, s in P['states'].items()} }; {time.time() - t0:.0f} s",
          flush=True)
    prob = Problem(P, DATASETS)
    n = prob.n
    start = {'b_log': jnp.zeros((3, 2, n)), 'e_g': jnp.zeros((3, n)), 'e_full': jnp.zeros(n),
             'log_width': jnp.log(1500.), 'bloom_logit': jnp.zeros(4),
             'tau': jnp.zeros(len(DATASETS))}
    start.update({f'e_{k}_{t}': jnp.zeros(n) for k in ('lam', 'bias') for t in DATASETS})
    theta = levenberg_marquardt(prob, prob.pack(start), iterations, t0, 'OOT fit')
    parts = {k: np.asarray(v) for k, v in prob.residuals(theta, split=True).items()}
    chi2 = {t: float(parts[t] @ parts[t])/n_obs[t] for t in DATASETS}
    chi2_group = {t: (parts[t].reshape(-1, n)**2).mean(1).round(2).tolist() for t in DATASETS}
    v = prob.unpack(theta)
    b, g, full, width, bloom = prob.physical(v)
    b_use = B0*np.exp(np.asarray(v['b_log']))
    print('chi2/obs', {t: round(c, 2) for t, c in chi2.items()}, flush=True)
    print('chi2/obs per group', chi2_group, flush=True)
    print('sharing b (h, v, d x u, u^2): median', np.median(b_use, -1).round(4).tolist(),
          '; 10-90th percentiles', np.percentile(b_use, [10, 90], -1).round(4).tolist(),
          f'; bloom (row-1, row+1, h, d, lost) {np.asarray(bloom).round(3).tolist()}'
          f'; width {float(width):.0f}; tau {np.asarray(v["tau"]).round(3).tolist()}',
          flush=True)
    # WASP-39 b in transit (flat bottom), detector fixed: lambda, bias, tau free
    detector = {k: v[k] for k in ('b_log', 'e_g', 'e_full', 'log_width', 'bloom_logit')}
    prob_in = Problem(P, ('wasp39_in',), detector)
    start_in = {'tau': v['tau'][DATASETS.index('wasp39')][None],
                'e_lam_wasp39_in': v['e_lam_wasp39'] - 2.0, 'e_bias_wasp39_in': v['e_bias_wasp39']}
    theta_in = levenberg_marquardt(prob_in, prob_in.pack(start_in), iterations, t0,
                                   'in-transit fit (detector fixed)')
    r_in = np.asarray(prob_in.residuals(theta_in, split=True)['wasp39_in'])
    chi2_in = float(r_in @ r_in)/n_obs['wasp39_in']
    lam_out = np.asarray(prob.lam(v, 'wasp39'))
    lam_in = np.asarray(prob_in.lam(prob_in.unpack(theta_in), 'wasp39_in'))
    delta = np.full(len(P['edges']) + 1, np.nan)
    rows = slice(10 - P['r0'], 21 - P['r0'])
    for i in range(len(P['edges'])):
        cols = np.r_[False, P['column_bin'][1:-1] == i, False]
        if cols.any():
            delta[i] = 1 - lam_in[rows][:, cols].sum()/lam_out[rows][:, cols].sum()
    soss = {o: np.load(RUNS/f'soss/spectrum_self_ld_order{o}.npz') for o in (1, 2)}
    soss_depth = {round(e, 2): d for o in (2, 1) for e, d in zip(soss[o]['edges'][:-1],
                                                                 soss[o]['depth'])}
    depths = depth_bins(delta, P, soss_depth)
    print(f'in transit chi2/obs {chi2_in:.2f}; depths: model - SOSS rms '
          f"{depths['model_minus_soss_rms']:.0f} (mean {depths['model_minus_soss_mean']:.0f}); "
          f"cut - SOSS rms {depths['cut_minus_soss_rms']:.0f} (mean "
          f"{depths['cut_minus_soss_mean']:.0f})", flush=True)
    for row in depths['table']:
        print('   ', {k: round(x) if k != 'bin' else x for k, x in row.items()}, flush=True)
    results = dict(settings=dict(U=U, STEP_DN=STEP_DN, CLIP=CLIP, B0=B0, OOT=OOT,
                                 IN_TRANSIT=IN_TRANSIT, iterations=iterations,
                                 col_range=col_range),
                   n_obs=n_obs, blocks={t: s['blocks'] for t, s in P['states'].items()},
                   chi2_per_obs=chi2, chi2_per_obs_group=chi2_group,
                   b_median=np.median(b_use, -1).tolist(), width=float(width),
                   bloom=np.asarray(bloom).tolist(),
                   tau=np.asarray(v['tau']).tolist(), chi2_in=chi2_in, depths=depths)
    json.dump(results, open(f'{prefix}.json', 'w'), indent=1)
    np.savez_compressed(f'{prefix}_fit.npz', theta=np.asarray(theta),
                        theta_in=np.asarray(theta_in), lam_out=lam_out, lam_in=lam_in,
                        b=np.asarray(b), g=np.asarray(g), full=np.asarray(full),
                        bloom=np.asarray(bloom))
    print(f'saved {prefix}; {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
