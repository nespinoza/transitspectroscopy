"""Up-the-ramp counts per pixel with pixel boundaries that move as charge is stored (basic version).

Physical picture. A pixel collects the light that falls between its two boundaries. As a pixel
stores charge its collecting region shrinks, so each boundary moves towards the fuller pixel
and the neighbour collects the light in the strip that changed hands. The charge moved is the
light in that strip, so it depends on where the light sits inside the pixel, not only on the
counts of the two pixels. A pixel at full well still collects, and passes on what it cannot
hold: part lands on the pixels above and below (with a faint tail further out), the rest is
lost. Pixels that are full pass on what they receive, with the same loss again. The fraction a
full pixel passes on is a property of that pixel (the same columns lose more in every visit).

Model, one column at a time, rows along y:
  boundary between rows i and i+1:  y = i + 1/2 + s(Q[i+1]) - s(Q[i])
  s(Q) = a Q/WREF + b (-ln(1 - rho u) - rho u),  u = Q/W       (pixels; W = full well)
  dQ[i]/dt = light between the boundaries of pixel i, from a continuous profile of the light
  Q > W: the excess moves along the column with weights w(d), keep[i] of it arrives
The profile of the light across rows is a Gaussian core plus two-sided exponential wings, fitted
per visit and column to the rates of the first group; it only supplies the light in the strips
that change hands, the rate of every pixel stays free. Recorded counts have the inter-pixel
capacitance removed (fixed values) and go through the lamp curve (fixed); there is no free
curve, no map of onsets and no map of amounts of sharing.

  python prism_multi/pixel_subpix.py <tag> <maxiter> [flat] [noipc] [nsubN] [from<tag>] [preN]
      [onekeep]
    (from validation/)
    flat       the light at a boundary is the mean of the two pixels (pixel space, for comparison)
    noipc      keep the inter-pixel capacitance in the data
    from<tag>  start from the parameters of an earlier run; with <maxiter> 0, no training
    preN       held-out visit: the light is fitted on the first N groups only (before any pixel
               fills), then the walls with the light frozen; later groups are then predictions
    onekeep    one arriving fraction for all pixels (as in the first version)
    noise      fit the counts gained per group with their own noise (Poisson on the median of
               NINT integrations plus read noise, floor SIG), pseudo-Huber beyond HUB sigma;
               nothing is pinned to one group
    off        a zero-point offset per pixel and visit (DN), Gaussian prior of OFFSIG DN; with
               noise it only enters the gain of group 1 and is solved in closed form
    fwd        forward model in recorded counts: charge, inverse lamp curve, capacitance only
               between pixels that are not full (a full pixel reads its plateau), offset;
               compared with the recorded counts, nothing is removed from the data
    fg         a first-group factor per visit (the group-1 deficit that follows the light)
    offfaint   offsets free only for faint pixels (group 1 below 5 kDN); brighter pixels take the
               mean of the faint pixels of the same row parity in that visit
    toi        add the three TOI-4010 visits to the training (two adjacent full pixels)
    spill2     a filling pixel also spills A2 exp((Q - W)/L2) of its incoming light (capped at
               A2 from the wall on), passed on like the excess; A2, L2 shared
    spillw     from the wall on, the passed-on fraction changes by A2 (1 - exp(-C/L2)), C the
               charge the pixel has spilled so far; A2 (|A2| < 0.3) and L2 shared
    kern2      what is passed on lands at distance d with exp(-(d-1)/L1) + B exp(-(d-1)/L2)
Reads runs/prism_multi/pixel/medians.npz (median ramps of 13 visits). Trains on 12 visits and
tests on WASP-39 out of transit with only the light fitted (and the wall of the pixels
that reach it in that visit). Writes
runs/prism_multi/pixel/subpix_<tag>.npz and .log.
"""

import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import ndtr
from scipy.optimize import least_squares, minimize

jax.config.update('jax_enable_x64', True)
sys.path.insert(0, 'prism_multi')
import prism_colsum_lc as C  # noqa: E402

TAG, MAXIT, ARGS = sys.argv[1], int(sys.argv[2]), sys.argv[3:]


def option(name, default, cast=int):
    found = [a[len(name):] for a in ARGS if a.startswith(name)]
    return cast(found[0]) if found else default


FLAT, NOIPC, ONEKEEP = 'flat' in ARGS, 'noipc' in ARGS, 'onekeep' in ARGS
NOISE, OFF, FWD = 'noise' in ARGS, 'off' in ARGS, 'fwd' in ARGS
assert NOISE or not OFF, 'off needs noise'
FG, OFFFAINT, TOIV = 'fg' in ARGS, 'offfaint' in ARGS, 'toi' in ARGS
SPILL2, KERN2, SPILLW = 'spill2' in ARGS, 'kern2' in ARGS, 'spillw' in ARGS
assert not (SPILL2 and SPILLW), 'spill2 and spillw share h[9:11]'
H2 = np.array([-4., np.log(3000.), np.log(0.4), np.log(0.02), np.log(2.)])   # h[9:14]
if SPILLW:
    H2[:2] = 0., np.log(2e4)
NSUB, FROM, NPRE = option('nsub', 6), option('from', None, str), option('pre', 0)
OUT = Path('runs/prism_multi/pixel')
C0, C1 = 90, 126
AV, AH = 0.0058, 0.0068          # inter-pixel capacitance per vertical and horizontal neighbour
SIG, DW, NCAS, RK, WREF = 3., 100., 6, 5, 6.5e4
TRAIN = ['trappist1a', 'trappist1b', 'trappist1c', 'trappist1d', 'hats72', 'toi3714', 'toi3984',
         'kepler51', 'lp791', 'ph2a', 'wasp6', 'wasp19a']
TEST = ([a[4:] for a in ARGS if a.startswith('test')] or ['wasp39'])[0]   # test<visit>: held-out visit
if 'toi' in sys.argv[3:]:
    TRAIN = TRAIN + ['toi4010', 'toi4010b', 'toi4010c']
LAMP = C.own_curve('lamp')
W0 = float(LAMP(np.array(55.3e3)))
NINT, HUB, OFFSIG = 200, 4., 15.
LAMP_E = [float(e) for e in np.load(C.LAMP_CURVE)]


def unlamp(Q):
    """Inverse of the lamp curve (Newton steps from the charge itself), differentiable."""
    x = Q
    for _ in range(4):
        u = x/C.SC
        f = (u + sum(e*u**(m + 2) for m, e in enumerate(LAMP_E)))*C.SC - Q
        df = 1 + sum(e*(m + 2)*u**(m + 1) for m, e in enumerate(LAMP_E))
        x = x - f/df
    return x


def log(s):
    print(s, flush=True)
    with open(OUT/f'subpix_{TAG}.log', 'a') as f:
        f.write(s + '\n')


def prepare(X, rows, cols):
    """Patch hot pixels, remove the inter-pixel capacitance, cut the columns, apply the lamp curve.

    Parameters
    ----------
    X : ndarray
        Recorded counts, (groups, rows, columns).
    rows, cols : ndarray
        Detector rows and columns of X.

    Returns
    -------
    recorded, linear : ndarray
        Recorded counts and the lamp-linearised counts for columns C0 to C1 - 1.
    """
    X = X.astype(float).copy()
    for rr, cc in C.HOT:
        if rr in rows and cc in cols:
            i, j = list(rows).index(rr), list(cols).index(cc)
            X[:, i, j] = 0.5*(X[:, i, j - 1] + X[:, i, j + 1])
    Y = X
    if not NOIPC:
        P = np.pad(X, ((0, 0), (1, 1), (1, 1)), mode='edge')
        Y = X - AV*(P[:, :-2, 1:-1] + P[:, 2:, 1:-1] - 2*X) - AH*(P[:, 1:-1, :-2]
                                                                + P[:, 1:-1, 2:] - 2*X)
    j = (cols >= C0) & (cols < C1)
    return X[:, :, j], np.asarray(LAMP(Y[:, :, j]))


def cum_wing(d, B, hl, hr, xp=np):
    """Light of the wings below a point d rows from the centre of the trace."""
    return B*xp.where(d < 0, hl*xp.exp(xp.minimum(d, 0.)/hl),
                      hl + hr*(1 - xp.exp(-xp.maximum(d, 0.)/hr)))


def fit_profile(r, rows):
    """Continuous profile of the light across rows for one column.

    Parameters
    ----------
    r : ndarray
        Rate of every row (first group, lamp-linearised).
    rows : ndarray
        Detector rows.

    Returns
    -------
    ndarray
        Core amplitude, centre, width, wing density at the centre, wing lengths below and above.
    """
    from scipy.special import ndtr as nd
    use = (rows >= 10) & (rows <= 20)
    y = rows[use].astype(float)
    obs = np.log(np.maximum(r[use], 1.))
    core = (rows >= 13) & (rows <= 17)
    mu0 = np.sum(rows[core]*r[core])/np.sum(r[core])

    def pix(p):
        A, mu, sg, B, hl, hr = np.exp(p[0]), p[1], np.exp(p[2]), np.exp(p[3]), np.exp(p[4]), \
            np.exp(p[5])
        lo, hi = y - 0.5 - mu, y + 0.5 - mu
        return A*(nd(hi/sg) - nd(lo/sg)) + cum_wing(hi, B, hl, hr) - cum_wing(lo, B, hl, hr)

    p0 = np.array([np.log(r.max()/0.6), mu0, np.log(0.5), np.log(max(r[rows == 13][0], 1.)),
                   np.log(1.7), np.log(1.7)])
    lo_b = [-np.inf, mu0 - 0.4, np.log(0.25), -np.inf, np.log(0.4), np.log(0.4)]
    hi_b = [np.inf, mu0 + 0.4, np.log(1.0), np.inf, np.log(6.), np.log(6.)]
    res = least_squares(lambda p: np.log(np.maximum(pix(p), 1e-3)) - obs, p0, bounds=(lo_b, hi_b))
    p = res.x
    return np.array([np.exp(p[0]), p[1], np.exp(p[2]), np.exp(p[3]), np.exp(p[4]), np.exp(p[5])]), \
        np.sqrt(np.mean(res.fun**2))


z = np.load(OUT/'medians.npz')
z2 = np.load(OUT/'medians_extra.npz')          # visits cached later (TOI-4010, ...)
if TEST not in z.files and TEST not in z2.files:   # e.g. trappist1new, from medians_new.npz
    z2 = {**{k: z2[k] for k in z2.files}, TEST: np.load(OUT/'medians_new.npz')[TEST]}
rows, cols_all = z['rows'], z['cols']
cols = cols_all[(cols_all >= C0) & (cols_all < C1)]
NR, NC = len(rows), len(cols)
EDGE = jnp.asarray(rows[:-1] + 0.5)
REC, LIN, PROF = {}, {}, {}
open(OUT/f'subpix_{TAG}.log', 'w').close()
for k in TRAIN + [TEST]:
    REC[k], LIN[k] = prepare((z if k in z.files else z2)[k], rows, cols_all)
    fits = [fit_profile(LIN[k][0, :, j], rows) for j in range(NC)]
    PROF[k] = np.array([f[0] for f in fits]).T                  # (6, NC)
    log(f'{k:11s} groups {REC[k].shape[0]:2d}  profile: centre {np.median(PROF[k][1]):.3f}  core '
        f'width {np.median(PROF[k][2]):.3f}  wing/core at centre '
        f'{np.median(PROF[k][3]/(PROF[k][0]/(2.5066*PROF[k][2]))):.3f}  wing lengths '
        f'{np.median(PROF[k][4]):.2f} {np.median(PROF[k][5]):.2f}  rms of log fit '
        f'{np.median([f[1] for f in fits]):.3f}')
sg_all = np.array([PROF[k][2] for k in TRAIN + [TEST]])
log(f'core width per column, scatter between visits (median over columns): '
    f'{np.median(sg_all.std(0)):.3f} pixels around {np.median(sg_all):.3f}')

# starting walls: pixels that stop gaining counts show their own full well
top = np.max([REC[k].max(0) for k in TRAIN], axis=0)
flat_top = np.max([(REC[k][-1] - REC[k][-2] < 0.02*REC[k][0]) & (REC[k][-1] > 5.2e4)
                   for k in TRAIN], axis=0)
WQ0 = np.where(flat_top, (np.asarray(LAMP(top)) - W0)/1e3, 0.)
log(f'{int(flat_top.sum())} pixels show a plateau in training; their wall starts at it')


def spread(E, w):
    """Charge passed on along the column: w[d-1] of it lands d rows away on each side."""
    out = jnp.zeros_like(E)
    for d in range(1, RK + 1):
        out = out.at[d:].add(w[d - 1]*E[:-d])
        out = out.at[:-d].add(w[d - 1]*E[d:])
    return out


def shift_of(Q, W, h):
    """Movement of a boundary caused by the charge of one pixel, in pixels."""
    a, b, rho = jnp.exp(h[0]), jnp.exp(h[1]), 0.999*jax.nn.sigmoid(h[2])
    u = jnp.clip(Q/W, 0., 1.)
    return a*Q/WREF + b*(-jnp.log1p(-rho*u) - rho*u)


def model(lam, P, h, wq, kq, ng):
    """Stored charge at the end of every group.

    Parameters
    ----------
    lam : array
        Light per group for every pixel with all boundaries at rest, (rows, columns).
    P : array
        Profile of the light for every column, (6, columns), from fit_profile.
    h : array
        Shared parameters: a, b, rho of the boundary shift; wall; arriving fraction; weights of
        two rows away and of the tail; length of the tail; first-group time offset.
    wq : array
        Offset of the wall of every pixel, kDN.
    kq : array
        Offset of the arriving fraction of every pixel (logit), for the charge it passes on.
    ng : int
        Number of groups.

    Returns
    -------
    array
        Charge in lamp-linearised DN, (groups, rows, columns).
    """
    W = W0 + 2e3*h[3] + 1e3*wq
    keep = jax.nn.sigmoid(h[4] + kq)
    if KERN2:
        dd = jnp.arange(RK)
        wts = jnp.exp(-dd/jnp.exp(h[11])) + jnp.exp(h[12])*jnp.exp(-dd/jnp.exp(h[13]))
    else:
        wts = jnp.concatenate([jnp.ones(1), jnp.exp(h[5:6]),
                               jnp.exp(h[6] - jnp.arange(RK - 2)/jnp.exp(h[7]))])
    wts = 0.5*wts/wts.sum()
    A, mu, sg, B, hl, hr = P
    d0 = EDGE[:, None] - mu[None]
    c0, w0 = A*ndtr(d0/sg), cum_wing(d0, B, hl, hr, jnp)

    def sub(carry, dt):
        Q, Cx = carry
        s = shift_of(Q, W, h)
        x = s[1:] - s[:-1]                     # the boundary moves towards the fuller pixel
        if FLAT:
            dF = x*0.5*(lam[1:] + lam[:-1])
        else:
            dF = A*ndtr((d0 + x)/sg) - c0 + cum_wing(d0 + x, B, hl, hr, jnp) - w0
        J = lam + jnp.pad(dF, ((0, 1), (0, 0))) - jnp.pad(dF, ((1, 0), (0, 0)))
        if SPILL2:
            f = jax.nn.sigmoid(h[9])*jnp.exp(jnp.minimum((Q - W)/jnp.exp(h[10]), 0.))
            Jp = f*jnp.maximum(J, 0.)*dt
            Q = Q + J*dt - Jp + spread(keep*Jp, wts)
        else:
            Q = Q + J*dt
        kp = keep
        if SPILLW:                             # zero until the pixel fills, then grows with
            kp = jnp.clip(keep + 0.3*jnp.tanh(h[9])           # the charge spilled since
                          * (1 - jnp.exp(-Cx/jnp.exp(h[10]))), 0., 1.)
        for _ in range(NCAS):
            E = DW*jax.nn.softplus((Q - W)/DW)
            Q = Q - E + spread(kp*E, wts)
            Cx = Cx + E
        E = DW*jax.nn.softplus((Q - W)/DW)
        return (Q - E, Cx + E), Q - E

    dts = (jnp.ones(ng*NSUB)/NSUB).at[:NSUB].mul(1 + 0.01*h[8])
    Z = jnp.zeros_like(lam)
    return jax.lax.scan(sub, (Z, Z), dts)[1][NSUB - 1::NSUB]


def predict(lam, P, h, wq, kq, off, ng):
    """What is compared with the data: lamp-linearised charge, or recorded counts with fwd.

    A full pixel's node is clamped: it reads its own plateau and does not follow its neighbours
    through the capacitance. ``off`` is the zero-point offset of every pixel (DN).
    """
    S = model(lam, P, h, wq, kq, ng)
    if not FWD:
        return S + off
    W = W0 + 2e3*h[3] + 1e3*wq
    X = unlamp(S)
    m = jax.nn.sigmoid((W - S)/DW - 3.)
    Pd = jnp.pad(X, ((0, 0), (1, 1), (1, 1)), mode='edge')
    cap = AV*(Pd[:, :-2, 1:-1] + Pd[:, 2:, 1:-1] - 2*X) + AH*(Pd[:, 1:-1, :-2] + Pd[:, 1:-1, 2:]
                                                              - 2*X)
    return X + m*cap + off


def gains(A, xp=jnp):
    return xp.diff(xp.concatenate([xp.zeros_like(A[:1]), A]), axis=0)


def sigma_of(D):
    """Noise of the counts gained per group in a median of NINT integrations (DN)."""
    g = np.maximum(gains(D, np), 0.)
    return np.sqrt(SIG**2 + 0.5*np.pi/NINT*(g/C.GAIN + 2*C.READ_NOISE**2))


def fit_offset(D, S, sg):
    """Best zero-point offset of every pixel for the model S (no offset in it), in closed form.

    With the loss on counts gained per group the offset only changes the gain of group 1, so
    the best value under a Gaussian prior of OFFSIG is a shrunk group-1 difference.
    """
    if not OFF:
        return 0.
    o = (D[0] - S[0])*OFFSIG**2/(OFFSIG**2 + sg[0]**2)
    if OFFFAINT:
        faint = D[0] < 5e3
        odd = jnp.broadcast_to(jnp.asarray(rows % 2 == 1)[:, None], o.shape)
        mo = jnp.sum(jnp.where(faint & odd, o, 0.))/jnp.maximum(jnp.sum(faint & odd), 1)
        me = jnp.sum(jnp.where(faint & ~odd, o, 0.))/jnp.maximum(jnp.sum(faint & ~odd), 1)
        o = jnp.where(faint, o, jnp.where(odd, mo, me))
    return o


def misfit(D, S, sg):
    """Loss of one visit: counts gained per group with their noise, or the earlier one."""
    if NOISE:
        r = (gains(S) - gains(D))/sg
        return jnp.sum(HUB**2*(jnp.sqrt(1 + (r/HUB)**2) - 1))
    return jnp.sum(robust((D - S)/SIG))


def robust(r):
    return jnp.sqrt(1 + r**2) - 1


H0 = np.array([np.log(0.10), np.log(0.02), 2., 0., 1., np.log(0.04), np.log(0.003), np.log(1.5),
               0.])
NH = len(H0)
idx, n = {}, NH + NR*NC
for k in TRAIN:
    idx[k] = (n, n + NR*NC)
    n += NR*NC
IKQ = (n, n + NR*NC)                     # arriving fraction of every pixel
n += NR*NC
IFG = (n, n + len(TRAIN))                # first-group factor of every visit (percent)
n += len(TRAIN) if FG else 0
IH2 = (n, n + len(H2))                   # second spill and second kernel, last in the vector
n += len(H2)


def h_of(x, h, i):
    """Shared parameters with the first-group factor of training visit i."""
    return h.at[8].add(x[IFG[0] + i]) if FG else h
x0 = np.zeros(n)
x0[:NH] = H0
x0[NH:NH + NR*NC] = WQ0.ravel()
x0[slice(*IH2)] = H2
for k in TRAIN:
    x0[slice(*idx[k])] = np.log(np.maximum(LIN[k][0], 5.)).ravel()
DAT = REC if FWD else LIN               # what the model is compared with
Dj = {k: jnp.asarray(DAT[k]) for k in DAT}
SGj = {k: jnp.asarray(sigma_of(DAT[k])) for k in DAT}
Pj = {k: jnp.asarray(PROF[k]) for k in PROF}
WQ0j = jnp.asarray(WQ0)


def loss(x):
    h, wq = jnp.concatenate([x[:NH], x[slice(*IH2)]]), x[NH:NH + NR*NC].reshape(NR, NC)
    kq = x[slice(*IKQ)].reshape(NR, NC)*(0. if ONEKEEP else 1.)
    tot = 0.5*jnp.sum(x[IFG[0]:IFG[0] + len(TRAIN)]**2) if FG else 0.
    for i, k in enumerate(TRAIN):
        S = predict(jnp.exp(x[slice(*idx[k])].reshape(NR, NC)), Pj[k], h_of(x, h, i), wq, kq, 0.,
                    Dj[k].shape[0])
        off = fit_offset(Dj[k], S, SGj[k])
        S = S + off
        tot = tot + misfit(Dj[k], S, SGj[k]) + (0.5*jnp.sum((off/OFFSIG)**2) if OFF else 0.)
    return tot + jnp.sum(robust(wq - WQ0j)) + jnp.sum(robust(kq))


def run(fun, x, maxiter):
    vg = jax.jit(jax.value_and_grad(fun))

    def f(v):
        a, g = vg(jnp.asarray(v))
        return float(a), np.asarray(g, float)
    return minimize(f, x, jac=True, method='L-BFGS-B',
                    options=dict(maxiter=maxiter, maxfun=2*maxiter))


def class_masks(X):
    """Pixels and groups by state of the recorded counts, as in classes()."""
    pk = np.maximum.reduce([np.roll(X, s_, axis=a) for s_, a in ((1, 1), (-1, 1), (1, 2), (-1, 2))])
    full = pk > 53e3
    return (('quiet, 1-5 kDN', (X > 1e3) & (X < 5e3) & ~full),
            ('own 5-20 kDN', (X >= 5e3) & (X < 2e4) & ~full),
            ('own 20-40 kDN', (X >= 2e4) & (X < 4e4) & ~full),
            ('own 40-53 kDN', (X >= 4e4) & (X < 5.3e4) & ~full),
            ('own < 40 kDN, next to > 53', (X < 4e4) & full),
            ('own > 53 kDN', X >= 5.3e4))


def classes(X, D, S):
    """Median |miss|/increment by state, as in pixel_wall.py."""
    inc = np.diff(np.r_[np.zeros((1,) + X.shape[1:]), X], axis=0)
    miss = np.abs(np.asarray(S) - D)
    frac = miss/np.maximum(np.abs(inc), 30.)
    pk = np.maximum.reduce([np.roll(X, s_, axis=a) for s_, a in ((1, 1), (-1, 1), (1, 2), (-1, 2))])
    full = pk > 53e3
    out = {}
    for lab, sel in (('quiet, 1-5 kDN', (X > 1e3) & (X < 5e3) & ~full),
                     ('own 5-20 kDN', (X >= 5e3) & (X < 2e4) & ~full),
                     ('own 20-40 kDN', (X >= 2e4) & (X < 4e4) & ~full),
                     ('own 40-53 kDN', (X >= 4e4) & (X < 5.3e4) & ~full),
                     ('own < 40 kDN, next to > 53', (X < 4e4) & full),
                     ('own > 53 kDN', X >= 5.3e4)):
        if sel.sum():
            out[lab] = (float(np.median(frac[sel])), float(np.median(miss[sel])), int(sel.sum()))
    return out


LABS = ('quiet, 1-5 kDN', 'own 5-20 kDN', 'own 20-40 kDN', 'own 40-53 kDN',
        'own < 40 kDN, next to > 53', 'own > 53 kDN')
t0 = time.time()
log(f'{"pixel space (flat)" if FLAT else "sub-pixel profile"}; capacitance '
    f'{"kept" if NOIPC else "removed"}; {NSUB} steps per group; {n} parameters, {NH} shared; '
    f'start loss {float(loss(jnp.asarray(x0))):.0f}')
if FROM:
    zf = np.load(OUT/f'subpix_{FROM}.npz')
    xf, tf = zf['x'], [str(k) for k in zf['train']]
    x0 = x0.copy()                                 # copied by name; new visits keep their start
    x0[:NH + NR*NC] = xf[:NH + NR*NC]
    for i, k in enumerate(tf):
        if k in idx:
            a = NH + NR*NC*(1 + i)
            x0[slice(*idx[k])] = xf[a:a + NR*NC]
    a = NH + NR*NC*(1 + len(tf))
    if len(xf) >= a + NR*NC:                       # earlier runs may have no arriving fractions
        x0[slice(*IKQ)] = xf[a:a + NR*NC]
    if len(zf['h']) == NH + len(H2):
        x0[slice(*IH2)] = zf['h'][NH:]
    if FG and 'fg' in zf.files and len(zf['fg']) == len(tf):
        for i, k in enumerate(tf):
            if k in TRAIN:
                x0[IFG[0] + TRAIN.index(k)] = zf['fg'][i]
    log(f'starting from the parameters of {FROM}: loss {float(loss(jnp.asarray(x0))):.0f}')
x = x0
if MAXIT > 0:
    res = run(loss, x0, MAXIT)
    x = res.x
    log(f'fit: loss {res.fun:.0f} after {res.nit} iterations ({res.message}); '
        f'{time.time() - t0:.0f} s')
h, wq = np.r_[x[:NH], x[slice(*IH2)]], x[NH:NH + NR*NC].reshape(NR, NC)
kq = x[slice(*IKQ)].reshape(NR, NC)*(0. if ONEKEEP else 1.)
kqj = jnp.asarray(kq)
a_, b_, rho_ = np.exp(h[0]), np.exp(h[1]), 0.999/(1 + np.exp(-h[2]))
if KERN2:
    wts = np.exp(-np.arange(RK)/np.exp(h[11])) + np.exp(h[12])*np.exp(-np.arange(RK)/np.exp(h[13]))
    log(f'second kernel: L1 {np.exp(h[11]):.3f}, B {np.exp(h[12]):.4f}, L2 {np.exp(h[13]):.3f} rows')
else:
    wts = np.r_[1., np.exp(h[5]), np.exp(h[6] - np.arange(RK - 2)/np.exp(h[7]))]
wts = wts/wts.sum()
if SPILLW:
    log(f'from the wall: passed-on fraction changes by {0.3*np.tanh(h[9]):+.4f} with length '
        f'{np.exp(h[10]):.0f} DN of spilled charge')
if SPILL2:
    log(f'second spill: A2 {1/(1 + np.exp(-h[9])):.4f} of the incoming light at the wall, '
        f'L2 {np.exp(h[10]):.0f} DN')
log(f'boundary shift: a {a_:.4f} pixels per {WREF/1e3:.0f} kDN ({a_/WREF*1e6:.2f}e-6 per DN), '
    f'b {b_:.4f}, rho {rho_:.4f}')
uu = np.array([0.25, 0.5, 0.75, 0.9, 1.0])
ss = a_*uu*(W0 + 2e3*h[3])/WREF + b_*(-np.log1p(-rho_*uu) - rho_*uu)
log('  shift (pixels) at 25, 50, 75, 90, 100% of full well: ' + ' '.join(f'{v:.3f}' for v in ss))
log(f'wall {(W0 + 2e3*h[3])/1e3:.2f} kDN (lamp-linearised); arrives {1/(1 + np.exp(-h[4])):.3f}; '
    f'share by distance 1..{RK}: ' + ' '.join(f'{v:.4f}' for v in wts)
    + f'; first group {1 + 0.01*h[8]:.4f}')
kp = 1/(1 + np.exp(-(h[4] + kq)))
i15 = list(rows).index(15)
log('arriving fraction of the pixels of row 15 that show a plateau in training, by column: '
    + ' '.join(f'{c}:{v:.2f}' for c, v, f in zip(cols, kp[i15], flat_top[i15]) if f))
OFFS, pred = {}, {}
for i, k in enumerate(TRAIN):
    S0 = predict(jnp.exp(jnp.asarray(x[slice(*idx[k])].reshape(NR, NC))), Pj[k],
                 h_of(jnp.asarray(x), jnp.asarray(h), i),
                 jnp.asarray(wq), kqj, 0., REC[k].shape[0])
    OFFS[k] = np.asarray(fit_offset(Dj[k], S0, SGj[k]))*np.ones((NR, NC))
    pred[k] = classes(REC[k], DAT[k], np.asarray(S0) + OFFS[k])
log('training misfit, median |miss| / increment (median |miss| DN, number of values):')
for lab in LABS:
    v = np.array([pred[k][lab] for k in TRAIN if lab in pred[k]])
    if len(v):
        log(f'  {lab:28s}: {100*np.median(v[:, 0]):6.2f}% ({np.median(v[:, 1]):5.0f} DN, '
            f'n {int(v[:, 2].sum())})')

# ---- held-out visit: the light is fitted, and the wall of pixels that show their own plateau
hj = jnp.asarray(h)
ngT = REC[TEST].shape[0]
RT = REC[TEST]
MT = (RT[-1] - RT[-2] < 0.02*RT[0]) & (RT[-1] > 5.2e4)
wq_start = np.where(MT, (np.asarray(LAMP(RT[-1])) - W0 - 2e3*h[3])/1e3, wq)
MTj, wqj = jnp.asarray(MT), jnp.asarray(wq)


def loss_test(v):
    wt = jnp.where(MTj, v[NR*NC:2*NR*NC].reshape(NR, NC), wqj)
    hT = hj.at[8].add(v[2*NR*NC]) if FG else hj
    S = predict(jnp.exp(v[:NR*NC].reshape(NR, NC)), Pj[TEST], hT, wt, kqj, 0., ngT)
    off = fit_offset(Dj[TEST], S, SGj[TEST])
    S = S + off
    return misfit(Dj[TEST], S, SGj[TEST]) + (0.5*jnp.sum((off/OFFSIG)**2) if OFF else 0.)


v0 = np.r_[np.log(np.maximum(LIN[TEST][0], 5.)).ravel(), wq_start.ravel(), np.zeros(int(FG))]
if NPRE:
    wsj = jnp.asarray(wq_start)

    def loss_pre(u):
        S = model(jnp.exp(u.reshape(NR, NC)), Pj[TEST], hj, wsj, kqj, NPRE)
        return jnp.sum(robust((Dj[TEST][:NPRE] - S)/SIG))

    r1 = run(loss_pre, v0[:NR*NC], 3000)
    lam_j = jnp.asarray(r1.x)
    r2 = run(lambda w: loss_test(jnp.concatenate([lam_j, w])), v0[NR*NC:2*NR*NC], 3000)
    vT, nitT = np.r_[r1.x, r2.x], r1.nit
    log(f'held-out light from the first {NPRE} groups only; walls fitted after, light frozen')
else:
    rl = run(loss_test, v0, 3000)
    vT, nitT = rl.x, rl.nit
lamT = np.exp(vT[:NR*NC].reshape(NR, NC))
wqT = np.where(MT, vT[NR*NC:2*NR*NC].reshape(NR, NC), wq)
fgT = float(vT[2*NR*NC]) if FG else 0.
ST = np.asarray(predict(jnp.asarray(lamT), Pj[TEST], hj.at[8].add(fgT), jnp.asarray(wqT), kqj, 0.,
                        ngT))
FGS = x[IFG[0]:IFG[0] + len(TRAIN)] if FG else np.zeros(len(TRAIN))
if FG:
    log('first-group factor per visit: ' + ' '.join(
        f'{k} {1 + 0.01*(h[8] + g):.4f}' for k, g in zip(TRAIN + [TEST], list(FGS) + [fgT])))
offT = np.asarray(fit_offset(DAT[TEST], ST, np.asarray(SGj[TEST])))*np.ones((NR, NC))
ST = ST + offT
log(f'{int(MT.sum())} pixels of {TEST} show a plateau; their walls are fitted with the light')
log(f'held-out {TEST}, shared parameters frozen, light fitted ({nitT} iterations): '
    'median |miss| / increment')
for lab, v in classes(REC[TEST], DAT[TEST], ST).items():
    log(f'  {lab:28s}: {100*v[0]:6.2f}% ({v[1]:5.0f} DN, n {v[2]})')
log(f'held-out {TEST}, the same on the counts gained per group: median |miss| (DN), and in '
    'units of the noise')
SGT = np.asarray(SGj[TEST])
for lab, sel in class_masks(REC[TEST]):
    mg = np.abs(gains(ST, np) - gains(DAT[TEST], np))
    log(f'  {lab:28s}: {np.median(mg[sel]):6.0f} DN, {np.median((mg/SGT)[sel]):6.1f} sigma')
gain = lambda A: np.diff(np.concatenate([np.zeros((1,) + A.shape[1:]), A]), axis=0)  # noqa: E731
known = flat_top[i15]                    # columns whose row-15 pixel fills in a training visit
for lab, sel in (('all columns', np.ones(NC, bool)),
                 (f'the {int(known.sum())} columns whose row 15 fills in training', known),
                 ('the other columns', ~known)):
    log(f'held-out, {lab}: counts gained in each group, model - data (DN), median over columns; '
        'in brackets the data (kDN)')
    for r in range(12, 19):
        i = list(rows).index(r)
        dd = np.median(gain(DAT[TEST])[:, i][:, sel], 1)
        dm = np.median((gain(ST)[:, i] - gain(DAT[TEST])[:, i])[:, sel], 1)
        log(f'  row {r}: ' + ' '.join(f'{v:+6.0f}' for v in dm) + '   ('
            + ' '.join(f'{v/1e3:.2f}' for v in dd) + ')')
    tot = np.median((gain(ST) - gain(DAT[TEST])).sum(1)[:, sel], 1)
    log('  all rows: ' + ' '.join(f'{v:+6.0f}' for v in tot))
GD, GM = gain(DAT[TEST]), gain(ST)
log('held-out, change of the counts gained from group 1 to 2 (DN), median over columns: '
    'data | model')
for r in range(13, 18):
    i = list(rows).index(r)
    log(f'  row {r}: {np.median(GD[1, i] - GD[0, i]):+6.0f} | {np.median(GM[1, i] - GM[0, i]):+6.0f}')
if OFF:
    rs = lambda a: 1.4826*np.median(np.abs(a - np.median(a)))  # noqa: E731
    odd = (rows % 2 == 1)[:, None]
    for k, o in list(OFFS.items()) + [(TEST, offT)]:
        log(f'offsets {k:11s}: robust scatter {rs(o):5.1f} DN, odd minus even rows '
            f'{np.median(o[np.broadcast_to(odd, o.shape)]) - np.median(o[~np.broadcast_to(odd, o.shape)]):+5.1f}'
            f' DN, row 15 median {np.median(o[list(rows).index(15)]):+5.1f} DN')
np.savez(OUT/f'subpix_{TAG}.npz', x=x, h=h, wq=wq, kq=kq, rows=rows, cols=cols, train=TRAIN,
         test_model=ST, test_linear=LIN[TEST], test_recorded=REC[TEST], test_light=lamT,
         test_profile=PROF[TEST], test_wq=wqT, test_off=offT,
         offsets=np.array([OFFS[k] for k in TRAIN]), fg=FGS, test_fg=fgT, test=TEST)
log(f'done in {time.time() - t0:.0f} s')
