"""Joint physical model of non-linearity, charge migration and saturation (first version).

Causal chain, all pixels of a 2-D patch evolved together:
  light -> photocharge -> charge-dependent collection -> saturation and losses -> retained charge
  -> non-linear readout (Chebyshev) -> inter-pixel capacitance -> offset -> recorded counts.

Charge N is in lamp-linearised DN (gain fixed to 1). Before saturation, newly arriving light
nominally in pixel i is collected by j with P = alpha u_ij/(1 + U_i), u_ij = W(d_ij) [c_i - c_j]_+
/ NREF, where c is the charge (contrast elec) or the converted counts G(N) (contrast volt), and W an
anisotropic exponential kernel (l_x, l_y). The light moved is that of the source pixel (light own)
or the mean of the two (light mean). Above the full well of a pixel (per pixel), the excess is
removed; a fraction rho is passed on through a second kernel (l_x,sat, l_y,sat), either to pixels
with room left only (routing avail, as in the prompt) or to all neighbours, full ones re-emitting
it with the same loss (routing hop). Optionally rho changes with the charge a pixel has spilled
since it filled (spillw). Readout: G(N) = N + sum_k a_k H_k(x), x = 2N/NREF - 1, H_k = T_k with
value and slope removed at x = -1; capacitance among pixels that are not full; zero-point offset
per pixel (closed form, faint pixels only); first-group factor per visit.

  python prism_multi/pixel_phys.py selftest
  python prism_multi/pixel_phys.py <tag> <maxiter> [elec|volt] [own|mean] [avail|hop] [spillw]
         [from<tag>] [init<subpix tag>]          (from validation/)
Trains on 15 visits (the 12 of pixel_subpix.py and TOI-4010 x3), tests on WASP-39 out of transit.
Writes runs/prism_multi/pixel/phys_<tag>.npz and .log.
"""

import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

jax.config.update('jax_enable_x64', True)
sys.path.insert(0, 'prism_multi')
import prism_colsum_lc as C  # noqa: E402

ARGS = sys.argv[1:]
VOLT, MEAN, HOP, SPILLW = 'volt' in ARGS, 'mean' in ARGS, 'hop' in ARGS, 'spillw' in ARGS
NREF, DW, NSUB, NCAS = 7e4, 100., 6, 6
AV, AH = 0.0058, 0.0068
OFFS = [(dy, dx) for dy in (-2, -1, 0, 1, 2) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]
PY, PX = 2, 1
LAMP = C.own_curve('lamp')
LAMP_E = [float(e) for e in np.load(C.LAMP_CURVE)]
W0 = float(LAMP(np.array(55.3e3)))


# ---------------------------------------------------------------- readout: Chebyshev response
def cheb_H(x):
    """H_k(x) = T_k(x) - T_k(-1) - T_k'(-1)(x + 1) for k = 2..6, stacked on the last axis."""
    T = [jnp.ones_like(x), x]
    for _ in range(5):
        T.append(2*x*T[-1] - T[-2])
    return jnp.stack([T[k] - (-1)**k - (-1)**(k - 1)*k**2*(x + 1) for k in range(2, 7)], -1)


def response(N, a):
    """Converted counts G(N) = N + sum a_k H_k(2N/NREF - 1); value 0 and slope 1 at N = 0."""
    return N + cheb_H(2*N/NREF - 1) @ a


def unlamp_np(Q):
    """Inverse of the lamp curve (numpy, for the starting coefficients)."""
    x = np.array(Q, float)
    for _ in range(6):
        u = x/C.SC
        f = (u + sum(e*u**(m + 2) for m, e in enumerate(LAMP_E)))*C.SC - Q
        df = 1 + sum(e*(m + 2)*u**(m + 1) for m, e in enumerate(LAMP_E))
        x = x - f/df
    return x


NGRID = np.linspace(0., 6.6e4, 34)
A0 = np.linalg.lstsq(np.asarray(cheb_H(jnp.asarray(2*NGRID/NREF - 1))),
                     unlamp_np(NGRID) - NGRID, rcond=None)[0]       # the lamp curve, inverted
G0GRID = unlamp_np(NGRID)


# ---------------------------------------------------------------- charge evolution
def sh(A, dy, dx, mode='edge'):
    """Value at (i, j) of A[i + dy, j + dx]; outside the patch, edge copies or zeros."""
    R_, C_ = A.shape
    P = jnp.pad(A, ((PY, PY), (PX, PX)), mode=mode)
    return P[PY + dy:PY + dy + R_, PX + dx:PX + dx + C_]


def kernel(lx, ly):
    return [jnp.exp(-jnp.sqrt((dx/lx)**2 + (dy/ly)**2)) for dy, dx in OFFS]


def evolve(F, Nsat, p, ng, dt0=1.):
    """Retained charge at the end of every group, and the charge lost so far.

    Parameters
    ----------
    F : array
        Light per group of every pixel before redistribution, (rows, columns).
    Nsat : array
        Full well of every pixel (lamp-linearised DN).
    p : dict
        alpha, lx, ly, rho0, lxs, lys, A2, L2 and the Chebyshev coefficients a.
    ng : int
        Number of groups.
    dt0 : float
        Length of the first group in group units (first-group factor).

    Returns
    -------
    N : array
        Retained charge, (groups, rows, columns).
    lost : array
        Charge lost (not passed on, or with nowhere to go), summed over the patch, per group.
    """
    Wp, Ws = kernel(p['lx'], p['ly']), kernel(p['lxs'], p['lys'])
    Wsum = sum(Ws)

    def step(carry, dt):
        N, Cx, lost = carry
        V = response(N, p['a']) if VOLT else N
        us = [w*jnp.maximum(V - sh(V, dy, dx), 0.)/NREF for w, (dy, dx) in zip(Wp, OFFS)]
        fac = p['alpha']/(1 + sum(us))
        dN = F
        for u, (dy, dx) in zip(us, OFFS):
            L = 0.5*(F + sh(F, dy, dx)) if MEAN else F
            T = fac*u*L
            dN = dN - T + sh(T, -dy, -dx, 'constant')
        N = N + dN*dt
        rho = p['rho0']
        if SPILLW:
            rho = jnp.clip(rho + p['A2']*(1 - jnp.exp(-Cx/p['L2'])), 0., 1.)
        for _ in range(NCAS):
            E = DW*jax.nn.softplus((N - Nsat)/DW)
            N, Cx = N - E, Cx + E
            Rr = rho*E
            if HOP:
                ws = [w/Wsum for w in Ws]
            else:
                m = jax.nn.sigmoid((Nsat - N)/DW - 3.)
                ms = [w*sh(m, dy, dx) for w, (dy, dx) in zip(Ws, OFFS)]
                tot = sum(ms)
                ws = [q/(tot + 1e-3*Wsum) for q in ms]
            got = 0.
            for w, (dy, dx) in zip(ws, OFFS):
                N = N + sh(Rr*w, -dy, -dx, 'constant')
                got = got + Rr*w
            lost = lost + jnp.sum(E - got)          # not passed on, or with nowhere to go
        E = DW*jax.nn.softplus((N - Nsat)/DW)
        N, lost = N - E, lost + jnp.sum(E)
        return (N, Cx + E, lost), (N, lost)

    dts = (jnp.ones(ng*NSUB)/NSUB).at[:NSUB].mul(dt0)
    Z = jnp.zeros_like(F)
    _, (Ns, ls) = jax.lax.scan(step, (Z, Z, 0.), dts)
    return Ns[NSUB - 1::NSUB], ls[NSUB - 1::NSUB]


def readout(N, Nsat, a, ipc=True):
    """Recorded counts (before the offset): response, then capacitance among pixels not full."""
    X = response(N, a)
    if not ipc:
        return X
    m = jax.nn.sigmoid((Nsat - N)/DW - 3.)
    Pd = jnp.pad(X, ((0, 0), (1, 1), (1, 1)), mode='edge')
    cap = AV*(Pd[:, :-2, 1:-1] + Pd[:, 2:, 1:-1] - 2*X) + AH*(Pd[:, 1:-1, :-2] + Pd[:, 1:-1, 2:]
                                                              - 2*X)
    return X + m*cap


# ---------------------------------------------------------------- synthetic tests
def selftest():
    """Tests A, C, E, F, G of the specification on a 15 x 9 grid."""
    R_, C_, ng = 15, 9, 8
    base = dict(alpha=0.5, lx=0.4, ly=0.6, rho0=0.7, lxs=0.2, lys=0.3, A2=0.2, L2=3e3,
                a=jnp.asarray(A0))
    big = jnp.full((R_, C_), 1e9)
    ok = []

    def rep(name, cond, msg):
        ok.append(cond)
        print(f'{"PASS" if cond else "FAIL"} {name}: {msg}')

    F = jnp.asarray(np.random.default_rng(1).uniform(500, 5000, (R_, C_)))
    p = dict(base, alpha=0., a=jnp.zeros(5))
    N, _ = evolve(F, big, p, ng)
    lin = np.arange(1, ng + 1)[:, None, None]*np.asarray(F)
    rep('A linear', np.allclose(np.asarray(readout(N, big, p['a'], False)), lin, rtol=1e-12),
        f'max |ramp - F t| {np.abs(np.asarray(N) - lin).max():.2e} DN')
    p = dict(base)
    N, _ = evolve(jnp.full((R_, C_), 3000.), big, p, ng)
    rep('C uniform', float(jnp.ptp(N[-1])) < 1e-6, f'spread of the last group {float(jnp.ptp(N[-1])):.2e} DN')
    Fb = jnp.full((R_, C_), 200.).at[7, 4].set(8000.).at[6, 4].set(3000.)
    for name in ('own', 'mean'):
        global MEAN
        MEAN = name == 'mean'
        N, _ = evolve(Fb, big, p, ng)
        gen = ng*float(jnp.sum(Fb))
        rep(f'E conservation ({name})', abs(float(jnp.sum(N[-1])) - gen) < 1e-6*gen,
            f'retained - generated {float(jnp.sum(N[-1])) - gen:+.3e} DN of {gen:.3e}')
        Fi = jnp.full((R_, C_), 200.).at[7, 4].set(8000.)             # isolated bright pixel
        d = np.asarray(evolve(Fi, big, p, ng)[0][-1] - ng*Fi)
        rep(f'D bright pixel ({name})', d[7, 4] < 0 and d[8, 4] > 0 and d[7, 5] > 0 and d[6, 4] > 0,
            f'own {d[7, 4]:+.0f}, below {d[8, 4]:+.0f}, above {d[6, 4]:+.0f}, side {d[7, 5]:+.0f}, '
            f'diagonal {d[8, 5]:+.0f} DN')
    MEAN = 'mean' in ARGS
    Ns = jnp.full((R_, C_), 6e4)
    for routing in ('avail', 'hop'):
        global HOP
        HOP = routing == 'hop'
        for nfull, Fs in (('F one full', jnp.full((R_, C_), 300.).at[7, 4].set(2.5e4)),
                          ('G two full', jnp.full((R_, C_), 300.).at[7, 4].set(2.5e4)
                           .at[6, 4].set(2.2e4))):
            N, lost = evolve(Fs, Ns, p, ng)
            gen = ng*float(jnp.sum(Fs))
            out = gen - float(jnp.sum(N[-1])) - float(lost[-1])
            flat = float(N[-1, 7, 4] - N[-2, 7, 4])
            rep(f'{nfull} ({routing})', float(N.max()) <= 6e4 and abs(flat) < 5 and abs(out) < 1e-6*gen,
                f'max charge {float(N.max()):.0f} (wall 60000), last gain of the full pixel '
                f'{flat:+.2f} DN, lost {float(lost[-1])/gen:.4f} of the light, unaccounted '
                f'{out:+.2e} DN; neighbour below gains {float(N[-1, 8, 4] - N[-2, 8, 4]):.0f} '
                f'DN in the last group (light {float(Fs[8, 4]):.0f})')
    HOP = 'hop' in ARGS
    print('all passed' if all(ok) else 'SOME FAILED')


if ARGS and ARGS[0] == 'selftest':
    selftest()
    sys.exit()

# ---------------------------------------------------------------- data
TAG, MAXIT = ARGS[0], int(ARGS[1])
FROM = ([a[4:] for a in ARGS if a.startswith('from')] or [None])[0]
INIT = ([a[4:] for a in ARGS if a.startswith('init')] or [None])[0]
OUT = Path('runs/prism_multi/pixel')
C0, C1 = 90, 126
SIG, NINT, HUB, OFFSIG = 3., 200, 4., 15.
TRAIN = ['trappist1a', 'trappist1b', 'trappist1c', 'trappist1d', 'hats72', 'toi3714', 'toi3984',
         'kepler51', 'lp791', 'ph2a', 'wasp6', 'wasp19a', 'toi4010', 'toi4010b', 'toi4010c']
TEST = 'wasp39'
open(OUT/f'phys_{TAG}.log', 'w').close()


def log(s):
    print(s, flush=True)
    with open(OUT/f'phys_{TAG}.log', 'a') as f:
        f.write(s + '\n')


z1, z2 = np.load(OUT/'medians.npz'), np.load(OUT/'medians_extra.npz')
rows, cols_all = z1['rows'], z1['cols']
jc = (cols_all >= C0) & (cols_all < C1)
cols = cols_all[jc]
NR, NC = len(rows), len(cols)
REC = {}
for k in TRAIN + [TEST]:
    X = (z1 if k in z1.files else z2)[k].astype(float).copy()
    for rr, cc in C.HOT:
        if rr in rows and cc in cols_all:
            i, j = list(rows).index(rr), list(cols_all).index(cc)
            X[:, i, j] = 0.5*(X[:, i, j - 1] + X[:, i, j + 1])
    REC[k] = X[:, :, jc]


def gains(A, xp=jnp):
    return xp.diff(xp.concatenate([xp.zeros_like(A[:1]), A]), axis=0)


def sigma_of(D):
    g = np.maximum(gains(D, np), 0.)
    return np.sqrt(SIG**2 + 0.5*np.pi/NINT*(g/C.GAIN + 2*C.READ_NOISE**2))


ODD = np.broadcast_to((rows % 2 == 1)[:, None], (NR, NC))


def fit_offset(D, S, sg):
    """Zero-point offset (closed form, Gaussian prior); faint pixels only, the rest take the
    faint mean of their row parity."""
    o = (D[0] - S[0])*OFFSIG**2/(OFFSIG**2 + sg[0]**2)
    faint = D[0] < 5e3
    mo = jnp.sum(jnp.where(faint & ODD, o, 0.))/jnp.maximum(jnp.sum(faint & ODD), 1)
    me = jnp.sum(jnp.where(faint & ~ODD, o, 0.))/jnp.maximum(jnp.sum(faint & ~ODD), 1)
    return jnp.where(faint, o, jnp.where(ODD, mo, me))


def misfit(D, S, sg):
    r = (gains(S) - gains(D))/sg
    return jnp.sum(HUB**2*(jnp.sqrt(1 + (r/HUB)**2) - 1))


Dj = {k: jnp.asarray(REC[k]) for k in REC}
SGj = {k: jnp.asarray(sigma_of(REC[k])) for k in REC}

# ---------------------------------------------------------------- parameters
# shared: a2..a6 (5), alpha, lx, ly, rho0, lxs, lys, A2, L2  -> 13
NAMES = ['a2', 'a3', 'a4', 'a5', 'a6', 'alpha', 'lx', 'ly', 'rho0', 'lxs', 'lys', 'A2', 'L2']
H0 = np.r_[A0, 0., np.log(0.4), np.log(0.6), np.log(0.7/0.3), np.log(0.2), np.log(0.3), 0.,
           np.log(3e3)]
NH = len(H0)
n = NH + NR*NC                                  # then the full well of every pixel (kDN offset)
idx = {}
for k in TRAIN:
    idx[k] = (n, n + NR*NC)
    n += NR*NC
IFG = (n, n + len(TRAIN))
n += len(TRAIN)


def params(h):
    return dict(a=h[:5], alpha=jax.nn.sigmoid(h[5]), lx=jnp.exp(h[6]), ly=jnp.exp(h[7]),
                rho0=jax.nn.sigmoid(h[8]), lxs=jnp.exp(h[9]), lys=jnp.exp(h[10]),
                A2=0.3*jnp.tanh(h[11]), L2=jnp.exp(h[12]))


x0 = np.zeros(n)
x0[:NH] = H0
WQ0 = np.zeros((NR, NC))
for k in TRAIN:
    x0[slice(*idx[k])] = np.log(np.maximum(np.asarray(LAMP(REC[k][0])), 5.)).ravel()
if INIT:                                         # light and walls from a pixel_subpix.py fit
    zf = np.load(OUT/f'subpix_{INIT}.npz')
    tf = [str(k) for k in zf['train']]
    WQ0 = 2*zf['h'][3] + zf['wq']
    for i, k in enumerate(tf):
        if k in idx:
            a_ = 9 + NR*NC*(1 + i)
            x0[slice(*idx[k])] = zf['x'][a_:a_ + NR*NC]
x0[NH:NH + NR*NC] = WQ0.ravel()
WQ0j = jnp.asarray(WQ0)
GRIDj, G0j = jnp.asarray(NGRID), jnp.asarray(G0GRID)


def priors(h, wq, fg):
    """Response near the lamp curve (300 DN), monotonic; walls near their start; first group."""
    a = h[:5]
    dev = (response(GRIDj, a) - G0j)/300.
    slope = 1 + (jax.vmap(jax.grad(lambda q: cheb_H(2*q/NREF - 1) @ a))(GRIDj))
    return (0.5*jnp.sum(dev**2) + jnp.sum(jax.nn.softplus((0.3 - slope)/0.02))
            + jnp.sum(jnp.sqrt(1 + (wq - WQ0j)**2) - 1) + 0.5*jnp.sum(fg**2))


def predict(lam, wq, h, fg, ng):
    p = params(h)
    Nsat = W0 + 1e3*wq
    N, lost = evolve(lam, Nsat, p, ng, 1 + 0.01*fg)
    return readout(N, Nsat, p['a']), N, lost


def loss(x):
    h, wq = x[:NH], x[NH:NH + NR*NC].reshape(NR, NC)
    fg = x[IFG[0]:IFG[1]]
    tot = priors(h, wq, fg)
    for i, k in enumerate(TRAIN):
        S, _, _ = predict(jnp.exp(x[slice(*idx[k])].reshape(NR, NC)), wq, h, fg[i],
                          Dj[k].shape[0])
        S = S + fit_offset(Dj[k], S, SGj[k])
        tot = tot + misfit(Dj[k], S, SGj[k])
    return tot


def run(fun, x, maxiter):
    vg = jax.jit(jax.value_and_grad(fun))

    def f(v):
        a, g = vg(jnp.asarray(v))
        return float(a), np.asarray(g, float)
    return minimize(f, x, jac=True, method='L-BFGS-B',
                    options=dict(maxiter=maxiter, maxfun=2*maxiter))


def class_masks(X):
    pk = np.maximum.reduce([np.roll(X, s_, axis=a) for s_, a in ((1, 1), (-1, 1), (1, 2), (-1, 2))])
    full = pk > 53e3
    return (('quiet, 1-5 kDN', (X > 1e3) & (X < 5e3) & ~full),
            ('own 5-20 kDN', (X >= 5e3) & (X < 2e4) & ~full),
            ('own 20-40 kDN', (X >= 2e4) & (X < 4e4) & ~full),
            ('own 40-53 kDN', (X >= 4e4) & (X < 5.3e4) & ~full),
            ('own < 40 kDN, next to > 53', (X < 4e4) & full),
            ('own > 53 kDN', X >= 5.3e4))


# ---------------------------------------------------------------- fit
t0 = time.time()
log(f'contrast {"converted counts" if VOLT else "electrons"}; light moved {"mean of the two" if MEAN else "of the source"}; '
    f'routing {"hop" if HOP else "to pixels with room"}; {"rho grows with spilled charge" if SPILLW else "rho constant"}; '
    f'{n} parameters, {NH} shared; {len(TRAIN)} training visits')
if FROM:
    xf = np.load(OUT/f'phys_{FROM}.npz')['x']
    if len(xf) == n:
        x0 = xf
    log(f'starting from phys_{FROM}')
log(f'start loss {float(loss(jnp.asarray(x0))):.0f}')
x = x0
if MAXIT > 0:
    res = run(loss, x0, MAXIT)
    x = res.x
    log(f'fit: loss {res.fun:.0f} after {res.nit} iterations ({res.message}); {time.time() - t0:.0f} s')
h, wq = x[:NH], x[NH:NH + NR*NC].reshape(NR, NC)
fg = x[IFG[0]:IFG[1]]
p = {k_: np.asarray(v) for k_, v in params(jnp.asarray(h)).items()}
log(f'before saturation: alpha {p["alpha"]:.4f}, l_x {p["lx"]:.3f}, l_y {p["ly"]:.3f} pixels')
log(f'saturation: rho {p["rho0"]:.4f}' + (f' {p["A2"]:+.4f} (1 - exp(-C/{p["L2"]:.0f} DN))' if SPILLW else '')
    + f', l_x,sat {p["lxs"]:.3f}, l_y,sat {p["lys"]:.3f} pixels')
Ws = np.array([np.exp(-np.sqrt((dx/p['lxs'])**2 + (dy/p['lys'])**2)) for dy, dx in OFFS])
log('  passed-on charge by offset (dy, dx): ' + ' '.join(
    f'{o}:{w/Ws.sum():.3f}' for o, w in zip(OFFS, Ws) if w/Ws.sum() > 0.001))
gN = np.linspace(0, 6e4, 7)
log('response G(N) - lamp curve (DN) at N = 0, 10, ..., 60 kDN: ' + ' '.join(
    f'{v:+.0f}' for v in np.asarray(response(jnp.asarray(gN), jnp.asarray(h[:5]))) - unlamp_np(gN)))
log(f'full well: median {np.median(W0 + 1e3*wq)/1e3:.2f} kDN (lamp-linearised); first group per visit '
    + ' '.join(f'{k} {1 + 0.01*g:.4f}' for k, g in zip(TRAIN, fg)))

# ---------------------------------------------------------------- held-out visit
hj, wqj = jnp.asarray(h), jnp.asarray(wq)
RT = REC[TEST]
ngT = RT.shape[0]
MT = (RT[-1] - RT[-2] < 0.02*RT[0]) & (RT[-1] > 5.2e4)
MTj = jnp.asarray(MT)


def loss_test(v):
    wt = jnp.where(MTj, v[NR*NC:2*NR*NC].reshape(NR, NC), wqj)
    S, _, _ = predict(jnp.exp(v[:NR*NC].reshape(NR, NC)), wt, hj, v[-1], ngT)
    S = S + fit_offset(Dj[TEST], S, SGj[TEST])
    return misfit(Dj[TEST], S, SGj[TEST]) + 0.5*v[-1]**2


v0 = np.r_[np.log(np.maximum(np.asarray(LAMP(RT[0])), 5.)).ravel(), wq.ravel(), 0.]
rl = run(loss_test, v0, 3000)
vT = rl.x
lamT = np.exp(vT[:NR*NC].reshape(NR, NC))
wqT = np.where(MT, vT[NR*NC:2*NR*NC].reshape(NR, NC), wq)
ST, NT, lostT = predict(jnp.asarray(lamT), jnp.asarray(wqT), hj, vT[-1], ngT)
ST = np.asarray(ST)
offT = np.asarray(fit_offset(Dj[TEST], jnp.asarray(ST), SGj[TEST]))
ST = ST + offT
gen = np.arange(1, ngT + 1)*lamT.sum()
log(f'held-out {TEST}: light, walls of the {int(MT.sum())} pixels with a plateau and the first '
    f'group fitted ({rl.nit} iterations); first group {1 + 0.01*vT[-1]:.4f}')
log('  charge lost in the patch, per group (fraction of the light so far): '
    + ' '.join(f'{v:.4f}' for v in np.asarray(lostT)/gen) + '; left the patch: '
    + ' '.join(f'{v:.4f}' for v in (gen - np.asarray(NT).sum((1, 2)) - np.asarray(lostT))/gen))
SGT = np.asarray(SGj[TEST])
log('  median |miss| of the counts gained per group (DN), and in units of the noise:')
mg = np.abs(gains(ST, np) - gains(RT, np))
for lab, sel in class_masks(RT):
    log(f'    {lab:28s}: {np.median(mg[sel]):6.0f} DN, {np.median((mg/SGT)[sel]):6.1f} sigma')
GD, GM = gains(RT, np), gains(ST, np)
log('  counts gained in each group, model - data (DN), median over columns; in brackets the data (kDN)')
for r in range(12, 19):
    i = list(rows).index(r)
    log(f'    row {r}: ' + ' '.join(f'{v:+6.0f}' for v in np.median(GM[:, i] - GD[:, i], 1)) + '   ('
        + ' '.join(f'{v/1e3:.2f}' for v in np.median(GD[:, i], 1)) + ')')
log('    all rows: ' + ' '.join(f'{v:+6.0f}' for v in np.median((GM - GD).sum(1), 1)))
log('  change of the counts gained from group 1 to 2 (DN), median over columns: data | model')
for r in range(13, 18):
    i = list(rows).index(r)
    log(f'    row {r}: {np.median(GD[1, i] - GD[0, i]):+6.0f} | {np.median(GM[1, i] - GM[0, i]):+6.0f}')
i15 = list(rows).index(15)
d15 = ST[:, i15] - RT[:, i15]
log('  row 15, model - data, 16-84% over columns, groups 1-3: ' + ' '.join(
    f'[{np.percentile(d15[g], 16):+.0f},{np.percentile(d15[g], 84):+.0f}]' for g in range(3)))
np.savez(OUT/f'phys_{TAG}.npz', x=x, h=h, wq=wq, fg=fg, rows=rows, cols=cols, train=TRAIN,
         test_model=ST, test_recorded=RT, test_light=lamT, test_wq=wqT, test_off=offT,
         test_charge=np.asarray(NT))
log(f'done in {time.time() - t0:.0f} s')
