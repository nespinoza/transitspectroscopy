"""Feasibility test of a simpler detector model, on the visits whose cores never saturate.

Picture: the response depends on the accumulated charge only, not on the rate
(prism_count_only_test.py, to ~1e-3), so what a pixel records at a read is a fixed function of
the linear charge pattern around it at that read; no integration in time is needed. Charge moves
between pixel pairs by an amount set by both pixels' charges, and what one gains the other
loses. Then every pixel records its stored charge through one non-linearity shared by all
pixels.

  Q_p,k = lambda_p (k + 1 + tau)                         (linear charge at read k = 0, 1, ...)
  S_p   = Q_p + sum_q A_o(Q_q, Q_p)                       (pairs q at offset o from p)
  A_o(a, b) = W_SCALE U sum_{i<j} w_o,ij [B_i(a) B_j(b) - B_j(a) B_i(b)]   (a -> b)
  X_p   = U [s + R0(s) + NL_SCALE sum_m nl_m s^2 T_m(2s - 1)],   s = S_p/U

B_i: Bernstein polynomials of degree N_BERN on Q/U (clipped to [0, 1]); A_o(a, a) = 0 and
charge is conserved. Offsets o: horizontal (0, 1), vertical (1, 0), diagonal (1, +-1, one
law), and two away (2, 0), (0, 2). R0: the mean CRDS 0024 curve (recorded vs linear, slope 1 at
zero; the light absorbs the per-pixel gain). Per pixel and visit: light and bias (as in
prism_share_model.py); per visit tau. Fitted to the increments, whitened as in
prism_share_model.py, with a Huber loss (quadratic below HUBER, linear above: an absolute-error
fit when the misfit is many sigma).

  python prism_static_map.py fit <out prefix> <iterations> [datasets (comma list)] [cols]
  python prism_static_map.py predict <fit npz> <out prefix> [datasets] [cols]
fit: globals and nuisance on the given visits (default NONSAT; 'all': every training visit),
resuming <out prefix>_ckpt.npz if present (STATIC_WARM=<npz>: start the globals by name from an
earlier fit). predict: globals fixed; per visit, light and bias from the early reads only
(linear charge below Q_EARLY, at least two reads) and the rest predicted; reports the error of the
predicted reads. Use PRISM_SPLIT=train for the fit and PRISM_SPLIT=val for the held-out
integrations, or a visit left out of the fit. cols: first,last+1 (default 100,113).
Run from validation/.
"""
import sys, os, json, time
from pathlib import Path
from math import comb
import numpy as np
import jax
import jax.numpy as jnp
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault('PRISM_DATASETS', 'all')
import prism_share_model as M                                        # noqa: E402

NONSAT = ('kepler51', 'toi3714', 'wd0145', 'toi3984', 'kepler167')
OFFSETS = (((0, 1),), ((1, 0),), ((1, 1), (1, -1)), ((2, 0),), ((0, 2),))
if os.environ.get('STATIC_NO_TRANSFER', '0') == '1':        # baseline: non-linearity only
    OFFSETS = ()
N_BERN, N_NL = 7, 5
PAIRS = [(i, j) for i in range(N_BERN + 1) for j in range(i + 1, N_BERN + 1)]
W_SCALE, NL_SCALE, HUBER, Q_EARLY = 0.01, 0.01, 3., 1e4
# smoothness of the transfer laws: prior sd of the second differences of the (antisymmetric)
# Bernstein coefficient matrix along both charges (STATIC_SMOOTH; 0: off). Without it the
# laws extrapolate wildly into charge pairs only one visit samples
SMOOTH = float(os.environ.get('STATIC_SMOOTH', '0'))
# saturation (STATIC_SAT=1): each pixel holds at most its full well F_p, with a soft onset of
# length L (stored = F - L softplus((F - S)/L)); the excess goes to the neighbours in proportion
# to the split w (row - 1, row + 1, h, d) times their room 1 - stored/F, a fraction w_lost is
# never recorded; repeated SPILL_ITERS times so that it can cross filled pixels. The transfers
# act on the soft-capped linear charge. F_p = F + plateau offset + 300 e_dfull,p (prior N(0, 1))
SAT = os.environ.get('STATIC_SAT', '0') == '1'
SPILL_ITERS = 8
SPILL_DIRS = [((-1, 0), 0, 1.), ((1, 0), 1, 1.), ((0, -1), 2, 0.5), ((0, 1), 2, 0.5),
              ((-1, -1), 3, 0.25), ((-1, 1), 3, 0.25), ((1, -1), 3, 0.25), ((1, 1), 3, 0.25)]
U = M.U


def crds_mean_curve(P, idx):
    """Coefficients r_k of the recorded charge vs linear charge of the mean CRDS 0024 pixel
    (normalised to slope 1 at zero): X/U - s = sum_{k=2..6} r_k s^k, s = S/U."""
    lin = fits.getdata(M.CRDS/'jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)
    nr, nc = P['shape']
    lin = lin[:, 64 + P['r0']:64 + P['r0'] + nr, 1024 + P['c0']:1024 + P['c0'] + nc]
    c = lin.reshape(len(lin), -1)[:, idx]
    raw = np.linspace(0, 5.5e4, 200)
    linear = np.mean([sum(c[k, p]*raw**k for k in range(1, len(c)))/c[1, p]
                      for p in range(c.shape[1])], axis=0)          # linearised charge(raw)
    s, x = linear/U, raw/U
    A = np.stack([s**k for k in range(2, 7)], -1)
    return np.linalg.lstsq(A, x - s, rcond=None)[0]


def bernstein(u):
    u = jnp.clip(u, 0., 1.)
    return jnp.stack([comb(N_BERN, i)*u**i*(1 - u)**(N_BERN - i) for i in range(N_BERN + 1)])


def shift3(a, dy, dx, fill=0.):
    """a[..., r - dy, c - dx] over the last two axes (fill outside)."""
    p = max(abs(dy), abs(dx))
    padded = jnp.pad(a, [(0, 0)]*(a.ndim - 2) + [(p, p), (p, p)], constant_values=fill)
    nr, nc = a.shape[-2:]
    return padded[..., p - dy:p - dy + nr, p - dx:p - dx + nc]


def softcap(s, full, length):
    return full - length*jax.nn.softplus((full - s)/length)


def huber(r):
    a = jnp.abs(r)
    return jnp.where(a < HUBER, r, jnp.sign(r)*jnp.sqrt(jnp.maximum(2*HUBER*a - HUBER**2, 0.)))


class StaticProblem(M.Problem):
    """Static charge map: global pair transfers and non-linearity; light, bias, tau per visit."""

    def __init__(self, P, datasets, fixed=None, early=False):
        super().__init__(P, datasets)
        n = self.n
        glob = [('w', (len(OFFSETS), len(PAIRS))), ('nl', (N_NL,))] + (
            [('full_z', ()), ('alpha', ()), ('bloom_logit', (4,)), ('e_dfull', (n,))]
            if SAT else [])
        self.plateau = jnp.asarray(P['full'] - np.median(P['full'].ravel()[self.idx]))
        self.full_start = (float(np.median(P['full'].ravel()[self.idx])) - M.F_REF)/1000.
        self.fixed = fixed
        self.sizes = ([] if fixed else glob) + [('tau', (len(datasets),))] + [
            (f'e_{k}_{t}', (n,)) for t in datasets for k in ('lam', 'bias')]
        self.n_par = int(sum(np.prod(s) for _, s in self.sizes))
        self.offsets = dict(zip([name for name, _ in self.sizes],
                                zip(np.cumsum([0] + [int(np.prod(s)) for _, s in self.sizes]),
                                    [int(np.prod(s)) for _, s in self.sizes])))
        self.r0 = jnp.asarray(crds_mean_curve(P, self.idx))
        # reads used: all, or (predict) those with linear charge below Q_EARLY (at least two)
        self.weight = {}
        for t in datasets:
            g = self.obs[t][0].shape[0]
            q = np.asarray(self.lam0[t]).ravel()[self.idx][None]*np.arange(1, g + 1)[:, None]
            self.weight[t] = jnp.asarray(((q < Q_EARLY) | (np.arange(g)[:, None] < 2))
                                         if early else np.ones((g, n), bool))
        print(f'static map: {self.n_par} parameters', flush=True)

    def unpack(self, theta):
        out, i = {}, 0
        for name, s in self.sizes:
            k = int(np.prod(s))
            out[name] = theta[i:i + k].reshape(s)
            i += k
        if self.fixed:
            out.update(self.fixed)
        return out

    def recorded(self, v, lam, n_groups, tau):
        """Recorded counts (reads, rows, columns) of a light map."""
        q = lam[None]*(jnp.arange(n_groups)[:, None, None] + 1. + tau)
        if SAT:
            full = (M.F_REF + 1000.*v['full_z'] + self.plateau
                    + self.put(jnp.zeros(self.shape), 300.*v['e_dfull']))
            length = 1000.*jnp.exp(v['alpha'])
        b = bernstein((softcap(q, full, length) if SAT else q)/U)  # (basis, reads, r, c)
        s = q                                    # linear charge plus transfers (uncapped)
        for o, offs in enumerate(OFFSETS):
            w = jnp.zeros((N_BERN + 1, N_BERN + 1)).at[tuple(np.array(PAIRS).T)].set(v['w'][o])
            w = W_SCALE*U*(w - w.T)
            for dy, dx in offs:
                # pairs (p, p + (dy, dx)) inside the window: A(Q_p, Q_p+off), p -> p + off
                ys = slice(max(0, -dy), q.shape[1] - max(0, dy))
                xs = slice(max(0, -dx), q.shape[2] - max(0, dx))
                yt = slice(max(0, dy), q.shape[1] + min(0, dy))
                xt = slice(max(0, dx), q.shape[2] + min(0, dx))
                a = jnp.einsum('ikrc,ij,jkrc->krc', b[:, :, ys, xs], w, b[:, :, yt, xt])
                s = s.at[:, ys, xs].add(-a).at[:, yt, xt].add(a)
        if SAT:
            logits = jnp.concatenate([v['bloom_logit'], jnp.zeros(1)]) + jnp.log(M.BLOOM0)
            split = jax.nn.softmax(logits)
            total = s
            for _ in range(SPILL_ITERS):
                stored = softcap(total, full, length)
                excess = total - stored
                room = jnp.clip(1 - stored/full, 0., 1.)
                weight = [split[i]*w*shift3(room, -dy, -dx, 1.) for (dy, dx), i, w in SPILL_DIRS]
                norm = jnp.maximum(sum(weight), 1e-12)
                total = stored + sum(shift3(excess*wt/norm*(1 - split[4]), dy, dx)
                                     for ((dy, dx), _, _), wt in zip(SPILL_DIRS, weight))
            s = softcap(total, full, length)
        u = s/U
        nl = sum(self.r0[k]*u**(k + 2) for k in range(5))
        x, t_prev, t_cur = 2*u - 1, jnp.ones_like(u), 2*u - 1        # Chebyshev T_m(2u - 1)
        corr = v['nl'][0]*t_prev + v['nl'][1]*t_cur
        for m in range(2, N_NL):
            t_prev, t_cur = t_cur, 2*x*t_cur - t_prev
            corr = corr + v['nl'][m]*t_cur
        nl = nl + NL_SCALE*u**2*corr
        return U*(u + nl)

    def data_residual(self, v, i, t):
        d, white = self.obs[t]
        x = self.recorded(v, self.lam(v, t), d.shape[0], v['tau'][i])
        m = jnp.diff(jnp.concatenate([jnp.zeros((1,) + self.shape), x]), axis=0)
        m = m.reshape(len(m), -1)[:, self.idx].at[0].add(60.*v[f'e_bias_{t}'])
        r = jnp.einsum('pkl,lp->kp', white, d - m)
        return (huber(r)*self.weight[t]).ravel()

    def raw_residual(self, v, i, t):
        """Whitened residuals and DN residuals of the increments (reads, pixels), no Huber."""
        d, white = self.obs[t]
        x = self.recorded(v, self.lam(v, t), d.shape[0], v['tau'][i])
        m = jnp.diff(jnp.concatenate([jnp.zeros((1,) + self.shape), x]), axis=0)
        m = m.reshape(len(m), -1)[:, self.idx].at[0].add(60.*v[f'e_bias_{t}'])
        return jnp.einsum('pkl,lp->kp', white, d - m), d - m, d

    def prior(self, v):
        prior = [v['tau']/0.1] + [v[f'e_lam_{t}']/30 for t in self.datasets] + [
            v[f'e_bias_{t}'] for t in self.datasets]
        if not self.fixed:
            prior += [v['w'].ravel()/30, v['nl']/30]
            if SAT:
                prior += [jnp.atleast_1d(v['full_z'] - self.full_start)/3,
                          jnp.atleast_1d(v['alpha'])/2, v['bloom_logit']/2, v['e_dfull']]
            if SMOOTH and len(OFFSETS):
                w = jnp.zeros((len(OFFSETS), N_BERN + 1, N_BERN + 1)).at[
                    (slice(None),) + tuple(np.array(PAIRS).T)].set(v['w'])
                w = w - jnp.swapaxes(w, 1, 2)
                prior += [jnp.diff(w, 2, axis=1).ravel()/SMOOTH,
                          jnp.diff(w, 2, axis=2).ravel()/SMOOTH]
        return jnp.concatenate(prior)


def report(prob, theta, label):
    """Per visit: whitened chi2/obs, median |whitened residual| and median |residual|/increment,
    over the reads with weight 1 (fitted) and 0 (predicted)."""
    v = prob.unpack(theta)
    out = {}
    for i, t in enumerate(prob.datasets):
        r, dn, d = (np.asarray(a) for a in prob.raw_residual(v, i, t))
        wt = np.asarray(prob.weight[t])
        row = {}
        for name, m in (('fitted', wt), ('predicted', ~wt)):
            if m.sum():
                row[name] = dict(n=int(m.sum()), chi2_obs=float(np.mean(r[m]**2)),
                                 med_abs_white=float(np.median(np.abs(r[m]))),
                                 med_abs_rel=float(np.median(np.abs(dn[m]/np.maximum(d[m],
                                                                                    1.)))))
        out[t] = row
        print(label, t, json.dumps(row), flush=True)
    return out


def main():
    mode = sys.argv[1]
    M.ROOM0 = 1e6
    if mode == 'fit':
        prefix, iterations = sys.argv[2], int(sys.argv[3])
        rest = sys.argv[4:]
    else:
        fit_npz, prefix = sys.argv[2], sys.argv[3]
        rest = sys.argv[4:]
    datasets = (M.DATASETS if rest and rest[0] == 'all' else tuple(rest[0].split(','))
                if rest and rest[0] != '-' else NONSAT)
    cols = tuple(int(c) for c in rest[1].split(',')) if len(rest) > 1 else (100, 113)
    t0 = time.time()
    P = M.prepare('runs/prism_multi', cols)
    if mode == 'fit':
        prob = StaticProblem(P, datasets)
        start = {'w': np.zeros((len(OFFSETS), len(PAIRS))), 'nl': np.zeros(N_NL),
                 **({'full_z': prob.full_start, 'alpha': np.log(0.7), 'bloom_logit': np.zeros(4),
                     'e_dfull': np.zeros(prob.n)} if SAT else {}),
                 'tau': np.zeros(len(datasets)),
                 **{f'e_{k}_{t}': np.zeros(prob.n) for t in datasets for k in ('lam', 'bias')}}
        if os.environ.get('STATIC_WARM'):          # globals by name from an earlier fit
            warm = np.load(os.environ['STATIC_WARM'])
            start.update({k: warm[k] for k in start if k in warm.files
                          and warm[k].shape == np.shape(start[k])})
            print('warm start from', os.environ['STATIC_WARM'], flush=True)
        theta = prob.pack({k: jnp.asarray(x) for k, x in start.items()})
        if os.path.exists(f'{prefix}_ckpt.npz'):
            theta = jnp.asarray(np.load(f'{prefix}_ckpt.npz')['theta'])
            print('resuming', f'{prefix}_ckpt.npz', flush=True)
        r = prob.residuals(theta)
        print(f'start: robust cost {float(r @ r):.4g}; {time.time() - t0:.0f} s', flush=True)
        theta = M.levenberg_marquardt(prob, theta, iterations, t0, 'static fit',
                                      checkpoint=f'{prefix}_ckpt.npz')
        rep = report(prob, theta, 'train')
        v = prob.unpack(theta)
        np.savez(f'{prefix}.npz', theta=np.asarray(theta), datasets=json.dumps(datasets),
                 report=json.dumps(rep), **{k: np.asarray(v[k]) for k, _ in prob.sizes
                                             if not k.startswith(('e_lam', 'e_bias', 'tau'))})
        print('saved', f'{prefix}.npz', flush=True)
        return
    d = np.load(fit_npz)
    names = ['w', 'nl'] + (['full_z', 'alpha', 'bloom_logit', 'e_dfull'] if SAT else [])
    fixed = {k: jnp.asarray(d[k]) for k in names}
    prob = StaticProblem(P, datasets, fixed=fixed, early=True)
    start = {'tau': np.zeros(len(datasets)),
             **{f'e_{k}_{t}': np.zeros(prob.n) for t in datasets for k in ('lam', 'bias')}}
    theta = M.levenberg_marquardt(prob, prob.pack({k: jnp.asarray(x) for k, x in start.items()}),
                                  200, t0, 'early-read fit')
    rep = report(prob, theta, 'predict')
    json.dump(rep, open(f'{prefix}.json', 'w'), indent=1)
    print('saved', f'{prefix}.json', flush=True)


if __name__ == '__main__':
    main()
