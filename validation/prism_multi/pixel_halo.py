"""A simple per-pixel model on a small patch. One non-linearity (6 Chebyshev terms) and one halo for all pixels;
only the charge level where the halo starts differs per pixel.

    Q_p = lambda_p t                         light collected; t = group number, group 1 lasts 1 + tau
    E_p = w softplus((Q_p - q_p)/w)          charge above the pixel's onset q_p
    S_p = Q_p - (sum K) E_p + sum_q K(p - q) E_q
    L(X) = X + X^2/SC sum_n c_n T_n(2X/SC - 1) = S           X recorded, Chebyshev T_n

Kernel: K(dr, dc) = A_r exp(-(|dr| - 1)/l_r) exp(-|dc|/l_c) for dr != 0; A_c exp(-(|dc| - 1)/l_c) along the row.
Fitted to the median ramps of training visits with a robust (near L1) loss, all groups. WASP-39 is held out:
only its lambda are fitted, then the model is judged on it. The transit response is the Jacobian of S.
  python prism_multi/pixel_halo.py <tag> <q0 kDN> [halo 1/0] [maxiter]     from validation/
Output: runs/prism_multi/pixel/halo_<tag>.npz, .txt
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
Q0 = float(sys.argv[2])*1e3
HALO = (sys.argv[3] if len(sys.argv) > 3 else '1') == '1'
MAXIT = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
LOST = 'lost' in sys.argv[5:]       # a fraction of what a pixel gives away is never recorded
FREEZE = 'freeze' in sys.argv[5:]   # Chebyshev terms held at the lamp curve
SHARE = 'share' in sys.argv[5:]     # gentle sharing at the strength measured from FLAT4 noise (no new parameter)
BETA = 'beta' in sys.argv[5:]       # the same, with one free overall scale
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
V = {}
for k in TRAIN:
    r, t_, rows, cols = load(k)
    V[k] = np.median(r[:200], axis=0)
    del r
NR, NC = len(rows), len(cols)
for rr, cc in C.HOT:
    if rr in rows and cc in cols:
        i, j = list(rows).index(rr), list(cols).index(cc)
        for k in V:
            V[k][:, i, j] = 0.5*(V[k][:, i, j - 1] + V[k][:, i, j + 1])
log(f'patch rows {rows[0]}-{rows[-1]}, columns {cols[0]}-{cols[-1]} (fit {C0}-{C1 - 1}); {len(TRAIN)} training visits; groups: {[V[k].shape[0] for k in TRAIN]}')
inside = np.zeros((NR, NC), bool)
inside[:, PAD:-PAD] = True
# lamp curve as the starting Chebyshev terms
e = np.load('runs/prism_multi/brainstorm/lamp_own_curve.npy')
ug = np.linspace(0.005, 1.0, 400)
target = sum(c*ug**n for n, c in enumerate(e))
cheb0 = np.polynomial.chebyshev.chebfit(2*ug - 1, target, NK - 1)


def linearise(X, c):
    u = X/SC
    return X + X**2/SC*jnp.polynomial.chebyshev.chebval(2*u - 1, c) if False else X + X*u*sum(c[n]*_T(n, 2*u - 1) for n in range(NK))


def _T(n, x):
    return jnp.cos(n*jnp.arccos(jnp.clip(x, -1., 1.))) if n > 1 else (jnp.ones_like(x) if n == 0 else x)


KSHARE = jnp.array([[0.27, 0.61, 0.27], [0.64, 0., 0.64], [0.27, 0.61, 0.27]])*1e-6   # row, column, diagonal: noise
DR = jnp.arange(-6, 7.)[:, None]
DC = jnp.arange(-6, 7.)[None]


def kernel(h):
    Ar, Ac, lr, lc = jnp.exp(h[:4])
    K = Ar*jnp.exp(-(jnp.abs(DR) - 1)/lr)*jnp.exp(-jnp.abs(DC)/lc)*(DR != 0) + Ac*jnp.exp(-(jnp.abs(DC) - 1)/lc)*(DR == 0)*(DC != 0)
    return K


def model(lam, q, tau, h, ng):
    t = jnp.arange(1., ng + 1.).at[0].add(tau)
    Q = lam[None]*t[:, None, None]
    if not HALO:
        return Q
    E = WID*jax.nn.softplus((Q - q)/WID)
    K = kernel(h)
    gain = jax.vmap(lambda a: convolve2d(a, K, mode='same'))(E)
    keep = jax.nn.sigmoid(h[4]) if LOST else 1.
    S = Q - K.sum()*E + keep*gain
    if SHARE or BETA:
        scale = jnp.exp(h[5]) if BETA else 1.
        sh = jax.vmap(lambda a: convolve2d(a, KSHARE, mode='same'))(Q**2)
        S = S - scale*(KSHARE.sum()*Q**2 - sh)
    return S


# parameters: per visit lambda (scaled), q (scaled), globals
lam0 = {k: np.maximum(V[k][0], 5.) for k in TRAIN}
sizes = [('c', NK), ('h', 6), ('tau', 1), ('q', NR*NC)] + [(k, NR*NC) for k in TRAIN]
idx = {}
n_ = 0
for name, s_ in sizes:
    idx[name] = (n_, n_ + s_)
    n_ += s_
x0 = np.zeros(n_)
x0[slice(*idx['c'])] = cheb0
x0[slice(*idx['h'])] = np.r_[np.log([0.15, 0.03, 1.0, 1.0]), 1.5, 0.]
for k in TRAIN:
    x0[slice(*idx[k])] = np.log(lam0[k]).ravel()
Dv = {k: jnp.asarray(V[k]) for k in TRAIN}
ins = jnp.asarray(inside)


def unpack(x):
    q = Q0 + 5e3*x[slice(*idx['q'])].reshape(NR, NC)
    cc_ = jnp.asarray(cheb0) if FREEZE else x[slice(*idx['c'])]
    return cc_, x[slice(*idx['h'])], x[slice(*idx['tau'])][0]*0.01, q


def robust(r):
    return jnp.sqrt(1 + r**2) - 1


def loss(x):
    c, h, tau, q = unpack(x)
    tot = 0.
    for k in TRAIN:
        lam = jnp.exp(x[slice(*idx[k])].reshape(NR, NC))
        S = model(lam, q, tau, h, Dv[k].shape[0])
        r = (linearise(Dv[k], c) - S)/SIG
        tot = tot + jnp.sum(robust(r)*ins[None])
    # a weak prior: onsets scatter about their common level (scale 2 x 5 kDN), L1-like
    prior = jnp.sum(robust(x[slice(*idx['q'])]/2.))
    return tot + prior


vg = jax.jit(jax.value_and_grad(loss))
t0 = time.time()
f0, g0 = vg(jnp.asarray(x0))
log(f'{n_} parameters; first evaluation {time.time() - t0:.1f} s; start loss {float(f0):.1f}')
res = minimize(lambda x: tuple(np.asarray(a, float) for a in vg(jnp.asarray(x))), x0, jac=True, method='L-BFGS-B',
               options=dict(maxiter=MAXIT, maxcor=30, maxfun=int(1.2*MAXIT)))
x = res.x
log(f'loss {res.fun:.1f}, {res.nit} iterations, {time.time() - t0:.0f} s, {res.message}')
c, h, tau, q = unpack(jnp.asarray(x))
Ar, Ac, lr, lc = np.exp(np.asarray(h[:4]))
keep_ = float(jax.nn.sigmoid(h[4])) if LOST else 1.
xq_ = jnp.array([5e3, 1e4, 2e4, 3e4, 4e4, 5e4])
log('curve minus lamp curve at 5, 10, 20, 30, 40, 50 kDN (% of charge): ' + ' '.join(f'{v:+.2f}' for v in np.asarray(100*(linearise(xq_, c) - C.own_curve("lamp")(np.asarray(xq_)))/xq_)))
log(f'share of the excess that arrives somewhere: {keep_:.3f}; gentle sharing scale {float(jnp.exp(h[5])) if BETA else (1. if SHARE else 0.):.3f}')
K = np.asarray(kernel(h))
log(f'halo: A_r {Ar:.4f}, A_c {Ac:.4f}, l_r {lr:.2f}, l_c {lc:.2f} pixels; total kernel {K.sum():.3f}; tau {float(tau):+.4f}; Chebyshev {np.round(np.asarray(c), 4)}')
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
fo = jax.jit(jax.value_and_grad(lambda l: jnp.sum(robust((LXo - model(jnp.exp(l), q, tau, h, 5))/SIG)*ins[None])))
rl = minimize(lambda v: tuple(np.asarray(a, float).ravel() if a.ndim else float(a) for a in (lambda f_, g_: (f_, g_))(*fo(jnp.asarray(v.reshape(NR, NC))))), np.log(np.maximum(Mout[0], 5.)).ravel(), jac=True, method='L-BFGS-B', options=dict(maxiter=4000))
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
np.savez(OUT/f'halo_{TAG}.npz', J=J, S=Sw, est_limit=est['before the limit'], est_all=est['all groups'], est_base=base, x=x, rows=rows, cols=cols, q=qq, c=np.asarray(c), h=np.asarray(h), tau=float(tau), kernel=K)
(OUT/f'halo_{TAG}.txt').write_text('\n'.join(lines) + '\n')
