"""Per-pixel model with gradual delta-driven sharing plus a wall, on a small patch.

    Q_p = lambda_p t
    S0 = Q - sum F(p -> q) + sum F(q -> p),  F(p -> q) = K(p - q) gate((Q_p - q_p)/w) softplus(Q_p - Q_q)   (gradual)
    wall: a pixel never holds more than its limit W_p. What would exceed it, E_p = soft(S_p - W_p), passes to its
    neighbours with the same kernel shape (normalised), a fraction 'keep' arriving; repeated so that excess reaching a
    full neighbour moves on (a cascade).
    L(X) = lamp terms below 20 kDN + 3 Chebyshev terms above = S

Per pixel: onset q_p and wall W_p (about a common level, 1 kDN scale). Warm start from delta_<from>.npz.
  python prism_multi/pixel_wall.py <tag> <maxiter> [from tag]     from validation/
"""
import sys
import time
from pathlib import Path

import numpy as np
import jax

jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp  # noqa: E402
from jax.scipy.signal import convolve2d  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_colsum_lc as C  # noqa: E402

TAG = sys.argv[1]
Q0 = 45e3
MAXIT = int(sys.argv[2])
FROM = sys.argv[3] if len(sys.argv) > 3 else 'wfl'
LOST = True
NCAS, EW = 4, 100.
DPOW = 'dpow' in sys.argv[4:]
NIT = int([a[5:] for a in sys.argv[4:] if a.startswith('selfc')][0]) if any(a.startswith('selfc') for a in sys.argv[4:]) else 0   # repeats of the arrangement
DAMP = 0.5
SP = 'sp' in sys.argv[4:]      # per-pixel amount of sharing for the core rows
LUD = 'lud' in sys.argv[4:]    # separate reach up, down and sideways
ROWAMT = 'rowamt' in sys.argv[4:]   # one amount of sharing for each of rows 14, 15 and 16
W39 = [a for a in sys.argv[4:] if a in ('w39A', 'w39B', 'w39all')]
W39 = W39[0] if W39 else None   # sharing amplitude grows as (difference / 20 kDN)^beta
PLAT = False     # onsets start from each pixel's measured plateau where it has one
BIG = False       # large starting amplitudes
GWS = (6000., 2500., 1000., 300.)  # the gate narrows in stages
if False:
    GWS = (6000.,)
WFREE = True   # the gate width is one free global parameter
EVAL = False     # keep the saved fit of this tag; repeat only the held-out test
if WFREE:
    GWS = (6000.,)
XLAMP, DW, GW, RK = 2e4, 100., 300., 2
OUT = Path('runs/prism_multi/pixel')
SC, SIG, WID, NK = 6e4, 3., 300., 6
C0, C1, PAD = 90, 126, 4
MEANS = ('wasp39', 'trappist1a', 'trappist1b', 'trappist1c', 'trappist1d')
lines = []


def log(s):
    lines.append(s)
    print(s, flush=True)


def load(k):
    d = 'runs/prism_multi/means' if k in MEANS else 'runs/prism_multi'
    ramps, times, first, rows, cols, block = C.load_blocks(C.VISITS[k], d)
    keep = first >= 1000
    ramps, times = ramps[keep], times[keep]
    ci = np.searchsorted(cols, np.arange(C0 - PAD, C1 + PAD))
    return ramps[:, :, :, ci], times, rows, cols[ci]


TRAIN = ['trappist1a', 'trappist1b', 'trappist1c', 'trappist1d', 'hats72', 'toi3714', 'toi3984', 'kepler51', 'lp791', 'ph2a', 'wasp6', 'wasp19a']
FULL = list(TRAIN)
HALVES = {'visA': ['trappist1a', 'trappist1c', 'hats72', 'toi3984', 'lp791', 'wasp6'],
          'visB': ['trappist1b', 'trappist1d', 'toi3714', 'kepler51', 'ph2a', 'wasp19a']}
VIS = [a for a in sys.argv[4:] if a in HALVES]
if VIS:
    TRAIN = [k for k in TRAIN if k in HALVES[VIS[0]]]   # train on half of the visits only
V = {}
for k in TRAIN:
    r, t_, rows, cols = load(k)
    V[k] = np.median(r[:200], axis=0)
    del r
NR, NC = len(rows), len(cols)
INS_EXTRA = {}
if W39:
    import json  # noqa: E402
    rW, tW, rowsW, colsW = load('wasp39')
    T0W = json.load(open('runs/wasp39/juliet/white_prism.json'))['t0'] - 2400000.5
    V['wasp39oot'] = np.median(rW[np.abs(tW - T0W) > 0.09], axis=0)
    del rW
    TRAIN = TRAIN + ['wasp39oot']
for rr, cc in C.HOT:
    if rr in rows and cc in cols:
        i, j = list(rows).index(rr), list(cols).index(cc)
        for k in V:
            V[k][:, i, j] = 0.5*(V[k][:, i, j - 1] + V[k][:, i, j + 1])
log(f'patch rows {rows[0]}-{rows[-1]}, columns {cols[0]}-{cols[-1]} (fit {C0}-{C1 - 1}); {len(TRAIN)} training visits; groups: {[V[k].shape[0] for k in TRAIN]}')
inside = np.zeros((NR, NC), bool)
inside[:, PAD:-PAD] = True
if W39:
    half = np.zeros((NR, NC), bool)
    lo_, hi_ = {'w39A': (90, 108), 'w39B': (108, 126), 'w39all': (90, 126)}[W39]
    half[:, (cols >= lo_) & (cols < hi_)] = True
    INS_EXTRA['wasp39oot'] = jnp.asarray(half & inside)
    log(f'WASP-39 out of transit in training, columns {lo_}-{hi_ - 1} only in the loss')
# the lamp below 20 kDN fixes three low-order terms (rate and intercept free per pixel)
d_ = np.load('runs/prism_multi/brainstorm/lamp_meds.npz')
mL = np.mean([d_[k] for k in ('2024', '2025', '2026')], axis=0).astype(float)
rate0 = (mL[10] - mL[0])/10
XL = mL - mL[0] + rate0
K_L = mL.shape[0]
tL = np.arange(K_L, dtype=float)
AA, BB, NL = np.zeros((3, 3)), np.zeros(3), 0
for r_ in range(10, 21):
    for c_ in range(16, 336):
        g = np.nonzero((XL[:, r_, c_] < XLAMP) & (tL >= 3))[0]
        if len(g) < 25 or rate0[r_, c_] < 40:
            continue
        x_ = XL[g, r_, c_]
        u_ = x_/SC
        D_ = np.stack([x_*u_**(n + 1) for n in range(3)], 1)
        P_ = np.c_[np.ones(len(g)), tL[g]]
        Pr = lambda v: v - P_ @ np.linalg.lstsq(P_, v, rcond=None)[0]
        Dp, yp = Pr(D_), Pr(x_)
        AA += Dp.T @ Dp
        BB += -Dp.T @ yp
        NL += 1
ELOW = np.linalg.solve(AA, BB)
U0 = XLAMP/SC
Lold = C.own_curve('lamp')
xq_ = np.array([5e3, 1e4, 2e4, 3e4, 4e4, 5e4])


def Lnp(x):
    u_ = x/SC
    return x + x*sum(ELOW[n]*u_**(n + 1) for n in range(3))


log(f'lamp below {XLAMP/1e3:.0f} kDN: {NL} pixels; three terms {np.round(ELOW, 4)}; minus the earlier lamp curve at 5, 10, 20, 30, 40, 50 kDN (%, above 20 kDN an extrapolation): ' + ' '.join(f'{v:+.2f}' for v in 100*(Lnp(xq_) - Lold(xq_))/xq_))
ELOWJ = jnp.asarray(ELOW)
ROW14, ROW15, ROW16 = (jnp.asarray(((rows == r_)[:, None] & np.ones(len(cols), bool)[None]).astype(float)) for r_ in (14, 15, 16))
CORE = jnp.asarray(((np.abs(rows - 15) <= 1)[:, None] & np.ones(len(cols), bool)[None]).astype(float)) if SP else jnp.zeros((len(rows), len(cols)))
WBASE = float(Lnp(56.0e3))


def _T(n, x):
    return jnp.ones_like(x) if n == 0 else (x if n == 1 else 2*x*x - 1)


def linearise(X, c):
    """Lamp terms below 20 kDN; above, three Chebyshev terms growing as the square of the distance from 20 kDN."""
    u = X/SC
    v = jnp.maximum(u - U0, 0.)/(1 - U0)
    return X + X*sum(ELOWJ[n]*u**(n + 1) for n in range(3)) + X*v**2*sum(c[n]*_T(n, 2*v - 1) for n in range(3))


OFF = [(dr, dc) for dr in range(-RK, RK + 1) for dc in range(-RK, RK + 1) if (dr, dc) != (0, 0)]
OR = jnp.array([o[0] for o in OFF], float)
OC = jnp.array([o[1] for o in OFF], float)
OK_ = np.ones((len(OFF), NR, NC), bool)
for n_o, (dr, dc) in enumerate(OFF):
    v_ = np.zeros((NR, NC), bool)
    v_[max(0, -dr):NR - max(0, dr), max(0, -dc):NC - max(0, dc)] = True   # neighbour inside the window
    OK_[n_o] = v_
OK_ = jnp.asarray(OK_)


def kernel(h):
    Au, Ad, Al, Ar, l_ = jnp.exp(h[:5])
    r2 = OR**2 + OC**2
    cos2, sin2 = OR**2/r2, OC**2/r2
    Av = jnp.where(OR > 0, Au, Ad)
    Ah = jnp.where(OC > 0, Ar, Al)
    if LUD:
        l_ = jnp.where(OR > 0, l_, jnp.exp(h[9]))*cos2 + jnp.exp(h[10])*sin2
    return (Av*cos2 + Ah*sin2)*jnp.exp(-(jnp.sqrt(r2) - 1)/l_)


ODR, ODC = jnp.array([o[0] for o in OFF]), jnp.array([o[1] for o in OFF])


def model(lam, q, tau, h, ng, gw=None, wq=None, sp=None):
    wq = WQ_CUR if wq is None else wq
    sp = SP_CUR if sp is None else sp
    scale = jnp.exp(sp*CORE + (h[11]*ROW14 + h[12]*ROW15 + h[13]*ROW16 if ROWAMT else 0.))
    gw = (jnp.exp(h[6]) if WFREE else GWS[-1]) if gw is None else gw
    gw = jnp.exp(h[6]) if WFREE else gw
    t = jnp.arange(1., ng + 1.).at[0].add(tau)
    Q = lam[None]*t[:, None, None]
    K = kernel(h)
    gate = jax.nn.sigmoid((Q - q)/gw)
    Wl = WBASE + 2e3*h[7] + 1e3*wq                                  # wall per pixel (linearised charge)
    Kn = K/K.sum()
    keepw = jax.nn.sigmoid(h[5])

    def share(X, gate_):
        """Gradual sharing driven by the charges X: what each pixel ends with, starting from the collected light Q."""
        def step(S, o):
            k_, dr, dc, ok_ = o
            dQ = DW*jax.nn.softplus((X - jnp.roll(X, (-dr, -dc), axis=(1, 2)))/DW)
            F = scale*k_*gate_*dQ*ok_*(jnp.exp(h[8]*jnp.log(jnp.maximum(dQ, 1.)/2e4)) if DPOW else 1.)
            return S - F + jnp.roll(F, (dr, dc), axis=(1, 2)), None
        return jax.lax.scan(step, Q, (K, ODR, ODC, OK_))[0]

    def wall(S):
        def wall_pass(S, _):
            E = EW*jax.nn.softplus((S - Wl)/EW)

            def move(acc, o):
                k_, dr, dc, ok_ = o
                return acc + jnp.roll(k_*E*ok_, (dr, dc), axis=(1, 2)), None

            arrive = jax.lax.scan(move, jnp.zeros_like(S), (Kn, ODR, ODC, OK_))[0]
            return S - E + keepw*arrive, None
        return jax.lax.scan(wall_pass, S, None, length=NCAS)[0]

    S = wall(share(Q, gate))                          # first arrangement, from the collected light
    if NIT:
        @jax.checkpoint
        def again(S, _):
            # sharing now sees the charges each pixel holds, including what it received; then the wall again
            new = wall(share(S, jax.nn.sigmoid((S - q)/gw)))
            return (1 - DAMP)*S + DAMP*new, jnp.max(jnp.abs(new - S))
        S, moves = jax.lax.scan(again, S, None, length=NIT)
        global LAST_MOVES
        LAST_MOVES = moves
    return S


# parameters: per visit lambda (scaled), q (scaled), globals
lam0 = {k: np.maximum(V[k][0], 5.) for k in TRAIN}
sizes = [('c', 3), ('h', 14), ('tau', 1), ('q', NR*NC), ('w', NR*NC), ('sp', NR*NC)] + [(k, NR*NC) for k in TRAIN]
idx = {}
n_ = 0
for name, s_ in sizes:
    idx[name] = (n_, n_ + s_)
    n_ += s_
x0 = np.zeros(n_)
x0[slice(*idx['c'])] = 0.
x0[slice(*idx['h'])] = np.r_[np.log([0.3, 0.3, 0.03, 0.03, 0.7] if BIG else [0.03, 0.03, 0.01, 0.01, 0.7]), 1.5, np.log(6000.), 0., 0., np.log(0.7), np.log(0.7), 0., 0., 0.]
if PLAT:
    pmax = np.max([V[k].max(0) for k in TRAIN], axis=0)
    has = pmax > 53e3
    x0[slice(*idx['q'])] = (np.where(has, Lnp(pmax), Q0) - Q0).ravel()/5e3
    log(f'pixels starting from a plateau: {has[:, PAD:-PAD].sum()}; median {np.median(Lnp(pmax)[has])/1e3:.1f} kDN')
for k in TRAIN:
    x0[slice(*idx[k])] = np.log(lam0[k]).ravel()
Dv = {k: jnp.asarray(V[k]) for k in TRAIN}
ins = jnp.asarray(inside)


def unpack(x):
    q = Q0 + 5e3*x[slice(*idx['q'])].reshape(NR, NC)
    cc_ = x[slice(*idx['c'])]
    return cc_, x[slice(*idx['h'])], x[slice(*idx['tau'])][0]*0.01, q, x[slice(*idx['w'])].reshape(NR, NC), x[slice(*idx['sp'])].reshape(NR, NC)


def robust(r):
    return jnp.sqrt(1 + r**2) - 1


def loss(x, gw):
    c, h, tau, q, wq, sp = unpack(x)
    tot = 0.
    for k in TRAIN:
        lam = jnp.exp(x[slice(*idx[k])].reshape(NR, NC))
        S = model(lam, q, tau, h, Dv[k].shape[0], gw, wq, sp)
        r = (linearise(Dv[k], c) - S)/SIG
        tot = tot + jnp.sum(robust(r)*INS_EXTRA.get(k, ins)[None])
    # a weak prior: onsets scatter about their common level (scale 2 x 5 kDN), L1-like
    prior = jnp.sum(robust(x[slice(*idx['q'])]/2.)) + jnp.sum(robust(x[slice(*idx['w'])]/1.)) + jnp.sum(robust(x[slice(*idx['sp'])]*CORE.ravel()/0.3)) + jnp.sum((x[slice(*idx['sp'])]*(1 - CORE.ravel()))**2) + 0.5*jnp.sum((x[slice(*idx['c'])]/1.)**2)
    return tot + prior


vg = jax.jit(jax.value_and_grad(loss))
t0 = time.time()
x = x0.copy()
if FROM.startswith('wall_'):
    xw = np.load(OUT/f'{FROM}.npz')['x']
    zf = np.load(OUT/f'{FROM}.npz')
    nh = len(zf['h'])
    hh = np.r_[xw[3:3 + nh], np.zeros(14 - nh)]
    if nh < 11:
        hh[9] = hh[10] = hh[4]                   # up, down and sideways start at the one length
    x[slice(*idx['c'])] = xw[0:3]
    x[slice(*idx['h'])] = hh
    x[slice(*idx['tau'])] = xw[3 + nh:4 + nh]
    x[slice(*idx['q'])] = xw[4 + nh:4 + nh + NR*NC]
    x[slice(*idx['w'])] = xw[4 + nh + NR*NC:4 + nh + 2*NR*NC]
    o_ = 4 + nh + 2*NR*NC
    if 'sp' in zf.files:
        x[slice(*idx['sp'])] = xw[o_:o_ + NR*NC]
        o_ += NR*NC
    TRAIN_FROM = [k for k in TRAIN if k != 'wasp39oot']
else:
    xw = np.load(OUT/f'delta_{FROM}.npz')['x']
    x[slice(*idx['c'])] = xw[0:3]
    x[slice(*idx['h'])] = np.r_[xw[3:10], 0., 0.]
    x[slice(*idx['tau'])] = xw[10:11]
    x[slice(*idx['q'])] = xw[11:11 + NR*NC]
    o_ = 11 + NR*NC
n_saved = (len(xw) - o_)//(NR*NC)                  # visits stored in the fit we start from, in their order
zs_ = np.load(OUT/f'{FROM}.npz') if FROM.startswith('wall_') else {}
saved = [str(v) for v in zs_['train']] if 'train' in getattr(zs_, 'files', []) else FULL + ['wasp39oot']
saved = saved[:n_saved]
for i_, k in enumerate(saved):
    if k in idx:
        x[slice(*idx[k])] = xw[o_ + i_*NR*NC:o_ + (i_ + 1)*NR*NC]
log(f'warm start: {sum(k in idx for k in saved)} visits carried over' + (f'; new: {[k for k in TRAIN if k not in saved]}' if any(k not in saved for k in TRAIN) else ''))
WQ_CUR = jnp.zeros((NR, NC))
SP_CUR = jnp.zeros((NR, NC))
log(f'warm start from {FROM}; wall starts at {WBASE/1e3:.1f} kDN (linearised), common to all pixels')
f0, g0 = vg(jnp.asarray(x), GWS[0])
log(f'{n_} parameters; first evaluation {time.time() - t0:.1f} s; loss at the start {float(f0):.1f}')
for gw_ in GWS:
    res = minimize(lambda v: tuple(np.asarray(a_, float) for a_ in vg(jnp.asarray(v), gw_)), x, jac=True, method='L-BFGS-B',
                   options=dict(maxiter=MAXIT//len(GWS), maxcor=30, maxfun=int(1.2*MAXIT/len(GWS))))
    x = res.x
    qs_ = np.asarray(unpack(jnp.asarray(x))[3])[list(rows).index(15), PAD:-PAD]
    log(f'  gate {gw_:.0f} DN: loss {res.fun:.0f}, {res.nit} iterations, {time.time() - t0:.0f} s; row 15 onset median {np.median(qs_)/1e3:.1f}, sd {qs_.std()/1e3:.2f} kDN; amplitudes {np.round(np.exp(x[slice(*idx["h"])][:5]), 3)}')
if not EVAL:
    log(f'loss {res.fun:.1f}, {res.message}')
c, h, tau, q, WQ_CUR, SP_CUR = unpack(jnp.asarray(x))
Au, Ad, Al, Ar_, ell = np.exp(np.asarray(h[:5]))
log(f'gate width {float(np.exp(h[6])) if WFREE else GWS[-1]:.0f} DN')
wl_ = np.asarray(WBASE + 2e3*h[7] + 1e3*WQ_CUR)
log(f'difference power beta {float(h[8]):+.3f}' if DPOW else 'difference power off')
if LUD:
    log(f'reach: up {float(jnp.exp(h[4])):.3f}, down {float(jnp.exp(h[9])):.3f}, sideways {float(jnp.exp(h[10])):.3f} pixels; second row over first: up {float(jnp.exp(-1/jnp.exp(h[4]))):.3f}, down {float(jnp.exp(-1/jnp.exp(h[9]))):.3f}')
if ROWAMT:
    log(f'row amounts: row 14 {float(jnp.exp(h[11])):.3f}, row 15 {float(jnp.exp(h[12])):.3f}, row 16 {float(jnp.exp(h[13])):.3f}')
if SP:
    sp_ = np.exp(np.asarray(SP_CUR))
    for r_ in (14, 15, 16):
        v_ = sp_[list(rows).index(r_), PAD:-PAD]
        log(f'sharing amount row {r_}: median {np.median(v_):.3f}, sd {v_.std():.3f}, 5-95% {np.percentile(v_, 5):.2f} {np.percentile(v_, 95):.2f}')
if NIT:
    lamc = jnp.exp(jnp.asarray(x[slice(*idx['wasp39oot' if 'wasp39oot' in TRAIN else TRAIN[0]])].reshape(NR, NC)))
    _ = model(lamc, q, tau, h, 5)
    log(f'repeats of the arrangement: {NIT}; largest change at each repeat (DN, a bright visit): ' + ' '.join(f'{float(v):.0f}' for v in LAST_MOVES))
log(f'wall: common {float(WBASE + 2e3*h[7])/1e3:.2f} kDN linearised = {float(np.interp(WBASE + 2e3*h[7], Lnp(np.linspace(0, 7e4, 7001)), np.linspace(0, 7e4, 7001)))/1e3:.2f} kDN recorded; row 15 sd {wl_[list(rows).index(15), PAD:-PAD].std():.0f} DN; rows 14, 16 sd {wl_[(rows == 14) | (rows == 16)][:, PAD:-PAD].std():.0f} DN; arrives {float(jax.nn.sigmoid(h[5])):.3f}')
keep_ = float(jax.nn.sigmoid(h[5])) if LOST else 1.
K = np.asarray(kernel(h))
log(f'sharing: up {Au:.4f}, down {Ad:.4f}, left {Al:.4f}, right {Ar_:.4f}, length {ell:.2f} pixels; kernel sum {K.sum():.3f}; arrives {keep_:.3f}; tau {float(tau):+.4f}')
log('fitted curve minus the earlier lamp curve at 5, 10, 20, 30, 40, 50 kDN (% of charge): ' + ' '.join(f'{v:+.2f}' for v in 100*(np.asarray(linearise(jnp.asarray(xq_), c)) - Lold(xq_))/xq_) + f'; terms above 20 kDN {np.round(np.asarray(c), 3)}')
qq = np.asarray(q)
q15_ = qq[list(rows).index(15), PAD:-PAD]
log(f'row 15 onset: median {np.median(q15_)/1e3:.1f} kDN, 16-84% {np.percentile(q15_, 16)/1e3:.1f} {np.percentile(q15_, 84)/1e3:.1f}')
rc = np.abs(rows - 15) <= 1
log(f'onset q: median {np.median(qq[:, PAD:-PAD])/1e3:.1f} kDN; rows 14-16 percentiles 16, 50, 84: {np.percentile(qq[rc][:, PAD:-PAD], [16, 50, 84]).round(-1)/1e3}; row 15 sd {qq[list(rows).index(15), PAD:-PAD].std()/1e3:.2f} kDN')


def classes(X, S, q_, name):
    """Median |miss|/increment by state, per group."""
    inc = np.diff(np.r_[np.zeros((1,) + X.shape[1:]), X], axis=0)
    miss = np.abs(np.asarray(S) - np.asarray(linearise(jnp.asarray(X), c)))
    frac = miss/np.maximum(np.abs(inc), 30.)
    pk = np.maximum.reduce([np.roll(X, s_, axis=a) for s_, a in ((1, 1), (-1, 1), (1, 2), (-1, 2))])
    full = pk > 53e3
    out = {}
    m_ins = inside[None]
    for lab, sel in (('quiet, 1-5 kDN', (X > 1e3) & (X < 5e3) & ~full), ('own 5-20 kDN', (X >= 5e3) & (X < 2e4) & ~full),
                     ('own 20-40 kDN', (X >= 2e4) & (X < 4e4) & ~full), ('own 40-53 kDN', (X >= 4e4) & (X < 5.3e4) & ~full),
                     ('own < 40 kDN, next to > 53', (X < 4e4) & full), ('own > 53 kDN', X >= 5.3e4)):
        s_ = sel & m_ins
        if s_.sum():
            out[lab] = (float(np.median(frac[s_])), float(np.median(miss[s_])), int(s_.sum()))
    return out


pred = {}
for k in TRAIN:
    lam = jnp.exp(jnp.asarray(x[slice(*idx[k])].reshape(NR, NC)))
    pred[k] = classes(V[k], model(lam, q, tau, h, V[k].shape[0]), qq, k)
log('training misfit, median |miss| / increment (median |miss| DN, number of values):')
for lab in ('quiet, 1-5 kDN', 'own 5-20 kDN', 'own 20-40 kDN', 'own 40-53 kDN', 'own < 40 kDN, next to > 53', 'own > 53 kDN'):
    v = [pred[k][lab] for k in TRAIN if lab in pred[k]]
    if v:
        a = np.array(v)
        log(f'  {lab:28s}: {100*np.median(a[:, 0]):6.2f}% ({np.median(a[:, 1]):5.0f} DN, n {int(a[:, 2].sum())})')
# ---- held-out WASP-39: only lambda is fitted
import json  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent/'brainstorm'))
import soss_fine as SF  # noqa: E402

rW, tW, _, _ = load('wasp39')
T0 = json.load(open('runs/wasp39/juliet/white_prism.json'))['t0'] - 2400000.5
in_t, oot = np.abs(tW - T0) < 0.035, np.abs(tW - T0) > 0.09
Mout, Min = np.median(rW[oot], axis=0), np.median(rW[in_t], axis=0)
del rW
for rr, cc in C.HOT:
    if rr in rows and cc in cols:
        i, j = list(rows).index(rr), list(cols).index(cc)
        for M in (Mout, Min):
            M[:, i, j] = 0.5*(M[:, i, j - 1] + M[:, i, j + 1])
LXo, LXi = np.asarray(linearise(jnp.asarray(Mout), c)), np.asarray(linearise(jnp.asarray(Min), c))
fo = jax.jit(jax.value_and_grad(lambda l, g_: jnp.sum(robust((LXo - model(jnp.exp(l), q, tau, h, 5, g_))/SIG)*ins[None])))
vl = np.log(np.maximum(Mout[0], 5.)).ravel()
final_g = float(jnp.exp(h[6])) if WFREE else GWS[-1]
stages = sorted({6000., 2500., 1000., final_g}, reverse=True)
stages = [g_ for g_ in stages if g_ >= final_g]
for g_ in stages:
    rl = minimize(lambda v: tuple(np.asarray(a, float).ravel() if a.ndim else float(a) for a in (lambda f_, g__: (f_, g__))(*fo(jnp.asarray(v.reshape(NR, NC)), g_))), vl, jac=True, method='L-BFGS-B', options=dict(maxiter=2500))
    vl = rl.x
    log(f'held-out light fit, gate {g_:.0f}: loss per value {rl.fun/(5*float(ins.sum())):.1f}, {rl.nit} iterations')
lamW = jnp.exp(jnp.asarray(rl.x.reshape(NR, NC)))
Sw = model(lamW, q, tau, h, 5)
pw = classes(Mout, Sw, qq, 'wasp39')
log('held-out WASP-39, shared parameters frozen, light fitted: median |miss| / increment')
for lab, v in pw.items():
    log(f'  {lab:28s}: {100*v[0]:6.2f}% ({v[1]:5.0f} DN, n {v[2]})')
J = jax.jvp(lambda l: model(l, q, tau, h, 5), (lamW,), (lamW,))[1]
Sw, J = np.asarray(Sw), np.asarray(J)
rs = np.abs(rows - 15) <= 5
meas = 1 - LXi[:, rs].sum(1)/LXo[:, rs].sum(1)
prd = J[:, rs].sum(1)/np.maximum(Sw[:, rs].sum(1), 1.)
log('dimming per group relative to group 1, measured against the Jacobian of the model')
for lo, hi in ((90, 105), (105, 121), (121, 126)):
    m = (cols >= lo) & (cols < hi)
    me, pr = meas[:, m].mean(1), prd[:, m].mean(1)
    log(f'  cols {lo}-{hi}: measured ' + ' '.join(f'{v:.3f}' for v in me/me[0]) + '  model ' + ' '.join(f'{v:.3f}' for v in pr/pr[0]))
# column depths: same dimming scaled, solved per column, no slope factor, groups before the limit or all
wl = C.wavelengths(cols)
pk = Mout[:, rs].max(1)
pk = np.maximum(np.maximum(pk, np.roll(pk, 1, 1)), np.roll(pk, -1, 1))
allow = pk < 53e3
noise2 = 3.**2 + np.maximum(Mout, 1.)/1.4/500
Y = LXo - LXi
fine = np.load(SF.OUT)['fine']
truth = np.array([SF.truth_for_bins(np.array([wl[j] - 1e-3, wl[j] + 1e-3]), wl, np.eye(len(wl))[j], 2.0, fine)[0] for j in range(len(wl))])[:, 0]*1e6
sel = np.nonzero((cols >= C0) & (cols < C1))[0]
curr = {}
Lsh = C.own_curve('lamp')
Ls_o, Ls_i = Lsh(Mout), Lsh(Min)
base = np.array([1 - (Ls_i[:allow[:, j].sum(), rs, j].sum(1)*(np.arange(1., allow[:, j].sum() + 1))).sum()/(Ls_o[:allow[:, j].sum(), rs, j].sum(1)*(np.arange(1., allow[:, j].sum() + 1))).sum() for j in range(NC)])
est = {}
for lab, mask in (('before the limit', allow), ('all groups', np.ones_like(allow))):
    d_ = []
    for j in range(NC):
        g = np.nonzero(mask[:, j])[0]
        Yc, Jc = Y[np.ix_(g, np.nonzero(rs)[0], [j])].ravel(), J[np.ix_(g, np.nonzero(rs)[0], [j])].ravel()
        w_ = 1/noise2[np.ix_(g, np.nonzero(rs)[0], [j])].ravel()
        d_.append((w_*Yc*Jc).sum()/(w_*Jc*Jc).sum())
    est[lab] = np.array(d_)
est['shared lamp curve, no factor'] = base
d_sum, d_samew = [], []
for j in range(NC):
    n_g = allow[:, j].sum()
    tk_ = np.arange(1., n_g + 1)
    Yc, Jc = Y[:n_g, rs, j].sum(1), J[:n_g, rs, j].sum(1)
    Yl, Jl = (Ls_o - Ls_i)[:n_g, rs, j].sum(1), J[:n_g, rs, j].sum(1)
    d_sum.append((tk_*Yc).sum()/(tk_*Jc).sum())
    d_samew.append((tk_*Yl).sum()/(tk_*Jl).sum())
est['column sums, model curve and Jacobian'] = np.array(d_sum)
est['column sums, lamp curve, model Jacobian'] = np.array(d_samew)
est['before the limit, group 2 only check'] = base*np.nan
W_ = wl[sel]
log('column depth against SOSS, about a quadratic over the patch; flat-bottom dimming, no slope factor (ppm)')
for lab in ('shared lamp curve, no factor', 'column sums, model curve and Jacobian', 'column sums, lamp curve, model Jacobian', 'before the limit', 'all groups'):
    v = 1e6*est[lab][sel] - truth[sel]
    cu = v - np.polyval(np.polyfit(W_, v, 2), W_)
    log(f'  {lab:32s}: mean {v.mean():+6.0f}, scatter {cu.std():5.0f}')
kmod = np.array([(np.arange(1., allow[:, j].sum() + 1)*J[:allow[:, j].sum(), rs, j].sum(1)).sum()/(np.arange(1., allow[:, j].sum() + 1)*Sw[:allow[:, j].sum(), rs, j].sum(1)).sum() for j in range(NC)])
kmeas = np.load('runs/prism_multi/brainstorm/wasp39_kappa.npz')
km_ = np.interp(cols, kmeas['wasp39_cols'], kmeas['wasp39_k'])
hp_ = lambda y: y - np.median(y)
from scipy.ndimage import median_filter  # noqa: E402
log(f'model factor from the Jacobian, columns {C0}-{C1 - 1}: median {np.median(kmod[sel]):.4f}, pattern {100*np.std((kmod - median_filter(kmod, 9, mode="nearest"))[sel]):.2f}%; measured factor pattern {100*np.std((km_ - median_filter(km_, 9, mode="nearest"))[sel]):.2f}%; r {np.corrcoef((kmod - median_filter(kmod, 9, mode="nearest"))[sel], (km_ - median_filter(km_, 9, mode="nearest"))[sel])[0, 1]:+.2f}')
np.savez(OUT/f'wall_{TAG}.npz', train=np.array(TRAIN), scale=np.asarray(jnp.exp(SP_CUR*CORE + (h[11]*ROW14 + h[12]*ROW15 + h[13]*ROW16 if ROWAMT else 0.))), sp=np.asarray(SP_CUR*CORE), lud=LUD, nit=NIT, damp=DAMP, wq=np.asarray(WQ_CUR), WBASE=WBASE, J=J, S=Sw, est_limit=est['before the limit'], est_all=est['all groups'], est_base=base, x=x, rows=rows, cols=cols, q=qq, c=np.asarray(c), h=np.asarray(h), tau=float(tau), kernel=K)
(OUT/f'wall_{TAG}.txt').write_text('\n'.join(lines) + '\n')
