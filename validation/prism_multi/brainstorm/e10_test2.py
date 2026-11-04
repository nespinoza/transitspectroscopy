"""E10 test of the one-law model; originally: reads after a fill, with a simple law measured off
the transit. One dimension per column: a pixel keeps (1 - s(Q)) of what arrives, s = exp(-(F -
X)/ell); what it refuses goes to rows +-1, a fraction beta lost (charge reaching a full pixel
moves on, so it walks along a saturated stretch); charge also crosses boundaries as a (Q_p -
Q_q)(lam_p + lam_q)/2. Recorded X = g(Q), lamp curve. Light from read 0. Nothing here is fitted
to the transit: a from the lamps, ell and beta from PG 1057+719 (or scanned). Response against
the real in-minus-out WASP-39 b difference, by state and in depth against SOSS. Run from
validation/.
"""

import sys, json

import numpy as np

sys.path.insert(0, 'prism_multi')
sys.path.insert(0, 'prism_multi/brainstorm')
import prism_colsum_lc as C
import soss_fine as S

B = 'runs/prism_multi/brainstorm/'
SC = 6e4
e = np.load(C.LAMP_CURVE)
gu = np.linspace(0, 1.5, 6001)
lu = gu + sum(c * gu ** (n + 2) for n, c in enumerate(e))
g = lambda s: np.interp(s / SC, lu, gu) * SC
L = lambda x: (
    (np.asarray(x) / SC + sum(c * (np.asarray(x) / SC) ** (n + 2) for n, c in enumerate(e))) * SC
)
fine = np.load(S.OUT)['fine']


def simulate(lam, full, a, ell, beta, K=5, tau=-0.005, steps=120):
    """X at reads (K, rows, cols). lam, full: (rows, cols)."""
    nr, nc = lam.shape
    q = np.zeros_like(lam)
    out = []
    dt = 1.0 / steps
    idx = np.arange(nr)
    for k in range(K):
        n_steps = int(round(steps * (1 + (tau if k == 0 else 0.0))))
        for _ in range(n_steps):

            def rate(qq):
                x = g(qq)
                s = np.exp(np.minimum((x - full) / ell, 0.0))
                # flow: A = lam + (1 - beta)/2 (shift(s A, +1) + shift(s A, -1)), one tridiagonal per col
                f = 0.5 * (1 - beta)
                M = np.zeros((nc, nr, nr))
                M[:, idx, idx] = 1.0
                sc = s.T  # (nc, nr)
                M[:, idx[1:], idx[:-1]] = -f * sc[:, :-1]
                M[:, idx[:-1], idx[1:]] = -f * sc[:, 1:]
                A = np.linalg.solve(M, lam.T[:, :, None])[:, :, 0].T
                dq = qq[1:] - qq[:-1]
                ml = 0.5 * (lam[1:] + lam[:-1])
                # transfers stop against a full pixel
                open_ = (1 - s[1:]) * (1 - s[:-1])
                flux = a * dq * ml * open_  # from row i+1 to row i when positive
                tr = np.zeros_like(lam)
                tr[:-1] += flux
                tr[1:] -= flux
                return A * (1 - s) + tr

            k1 = rate(q)
            q = q + dt * rate(q + 0.5 * dt * k1)
        out.append(g(q))
    return np.array(out)


ramps, times, first, rows, cols, block = C.load_blocks(C.VISITS['wasp39'], 'runs/prism_multi/means')
use = first >= 1000
ramps, times, first = ramps[use], times[use], first[use]
for r, c in C.HOT:
    if r in rows and c in cols:
        i, j = list(rows).index(r), list(cols).index(c)
        ramps[:, :, i, j] = 0.5 * (ramps[:, :, i, j - 1] + ramps[:, :, i, j + 1])


def med(a_, b_):
    k = (first >= a_) & (first + block <= b_)
    return np.median(ramps[k], axis=0), np.mean(first[k] + block / 2)


pre, tp = med(1000, 8200)
post, tq = med(15900, 21500)
inn, ti = med(11240, 14240)
f_ = (ti - tp) / (tq - tp)
xo = pre * (1 - f_) + post * f_
y = xo - inn
del ramps
cs = (cols >= 60) & (cols < 150)
rs = (rows >= 8) & (rows <= 23)
xo, y, inn = xo[:, rs][:, :, cs], y[:, rs][:, :, cs], inn[:, rs][:, :, cs]
cols_w, rows_w = cols[cs], rows[rs]
wl = C.wavelengths(cols)[cs]
# plateau per pixel: its level where it plateaus here, else a global level
inc = np.diff(xo, axis=0)
plate = (xo[-1] > 52e3) & (inc[-1] < 400.0)
full = np.where(plate, xo[-1] + 30.0, 55450.0)
edges = np.round(np.arange(0.76, 2.04, 0.04), 2)
truth = S.truth_for_bins(edges, wl, xo[-1].sum(0), 2.0, fine)
K = xo.shape[0]
zero = np.zeros((1,) + xo.shape[1:])
yi = np.diff(np.r_[zero, y], axis=0)
Xi = np.diff(np.r_[zero, xo], axis=0)
var = (2 * 7.1**2 + np.maximum(Xi, 10.0) / 1.4) * (np.pi / 2) * (1 / (150 * 20) + 1 / (650 * 20))
var[0] += 28.0**2 * (1 / (150 * 20) + 1 / (650 * 20))
rsel = np.abs(rows_w - 15) <= 5
start_full = np.r_[np.zeros((1,) + xo.shape[1:], bool), plate & (xo[:-1] > 53e3)] if False else None
pl = xo > 53e3
nb_full_end = np.zeros_like(pl)
for dy in (-1, 1):
    nb_full_end |= np.roll(pl, dy, 1)
started = np.r_[np.zeros((1,) + pl.shape[1:], bool), pl[:-1]]
nb_started = np.r_[np.zeros((1,) + pl.shape[1:], bool), nb_full_end[:-1]]
any_col_full = np.logical_or.accumulate(pl[:, rsel].any(1), axis=0)[:, None, :]
states = {
    'column before first fill': ~any_col_full,
    'after, far from a full pixel': any_col_full & ~nb_full_end & ~pl,
    'neighbour fills in the interval': nb_full_end & ~nb_started & ~pl,
    'neighbour full throughout': nb_started & ~pl,
    'own fill in the interval': pl & ~started,
}


import jax
import jax.numpy as jnp
import prism_onelaw as O

law = O.OneLaw()
STEPS = 50
full_j = jnp.asarray(full.T)  # (cols, rows)


def sim(lam, p, n):
    return np.transpose(
        np.asarray(law.simulate(jnp.asarray(lam.T), full_j, p, n, STEPS)), (0, 2, 1)
    )


def evaluate(theta, label, save=None):
    p = tuple(jnp.exp(jnp.asarray(theta)))
    sim_read0 = jax.jit(lambda l: law.simulate(l, full_j, p, 1, STEPS)[0])
    sim_all = jax.jit(lambda l: law.simulate(l, full_j, p, K, STEPS))
    lam = np.asarray(L(np.maximum(xo[0], 1.0)))
    for _ in range(5):
        m0 = np.asarray(sim_read0(jnp.asarray(lam.T))).T
        lam = lam * np.where(m0 > 30, xo[0] / np.maximum(m0, 1.0), 1.0)
    x0 = np.transpose(np.asarray(sim_all(jnp.asarray(lam.T))), (0, 2, 1))
    x1 = np.transpose(np.asarray(sim_all(jnp.asarray((lam * (1 - 0.0225)).T))), (0, 2, 1))
    J = (x0 - x1) / 0.0225
    Ji = np.diff(np.r_[zero, J], axis=0)
    mi = np.diff(np.r_[zero, x0], axis=0)
    dep_col = np.full(len(wl), np.nan)
    for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        dep_col[(wl >= lo) & (wl < hi)] = truth[b, 0]
    later = (
        np.r_[np.zeros((1,) + pl.shape[1:], bool), np.ones((K - 1,) + pl.shape[1:], bool)]
        & rsel[None, :, None]
    )
    print(
        f'--- {label}: absolute median |miss|/increment, later reads '
            f'{100 * np.median(np.abs((Xi - mi) / np.maximum(np.abs(mi), 200.0))[later]):.2f}%'
    )
    D = np.broadcast_to(dep_col[None, None], yi.shape)
    for name, st in states.items():
        m = st & rsel[None, :, None] & np.isfinite(D) & (np.abs(Ji) > 300)
        w = 1 / var[m]
        pred = D[m] * Ji[m]
        print(
            f'     {name:34s} n {m.sum():4d} ratio '
                f'{(w * yi[m] * pred).sum() / (w * pred * pred).sum():6.3f} '
            f'median |miss|/response {100 * np.median(np.abs((yi[m] - pred) / pred)):5.1f}%'
        )
    # depth per bin: pixel filter all reads, and column sums of data and response, reads 0..r
    w0 = 0.5 * (edges[:-1] + edges[1:])
    for nm, kw in (
        ('pixel filter, all reads', dict(kind='pixel', reads=K)),
        ('column sum, all reads', dict(kind='col', reads=K)),
        ('column sum, reads 0-3', dict(kind='col', reads=4)),
        ('column sum, reads 0-2', dict(kind='col', reads=3)),
    ):
        ds = []
        for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            c_ = (wl >= lo) & (wl < hi)
            if not c_.any():
                ds.append(np.nan)
                continue
            r = kw['reads']
            if kw['kind'] == 'pixel':
                jj, yy, vv = (
                    Ji[:r][:, rsel][:, :, c_].ravel(),
                    yi[:r][:, rsel][:, :, c_].ravel(),
                    var[:r][:, rsel][:, :, c_].ravel(),
                )
            else:
                jj = Ji[:r][:, rsel][:, :, c_].sum((1, 2))
                yy = yi[:r][:, rsel][:, :, c_].sum((1, 2))
                vv = var[:r][:, rsel][:, :, c_].sum((1, 2))
            ds.append((jj * yy / vv).sum() / (jj * jj / vv).sum())
        ds = np.array(ds)
        k = np.isfinite(ds) & np.isfinite(truth[:, 0])
        rr = 1e6 * (ds[k] - truth[k, 0])
        cu = rr - np.polyval(np.polyfit(w0[k], rr, 3), w0[k])
        print(
            f'     {nm:26s}: depth - SOSS mean {rr.mean():6.0f} rms {rr.std():5.0f} about '
                f'cubic {cu.std():5.0f}',
            flush=True,
        )
    if save:
        np.savez(save, J=J, x0=x0, xo=xo, y=y, var=var, wl=wl, cols=cols_w, rows=rows_w)


# fit the four numbers to WASP-39 absolute ramps (out of transit) to see whether fast ramps want another
# law; the response is still not used
from scipy.optimize import least_squares

sim_a = None


def abs_resid(theta):
    p = tuple(jnp.exp(jnp.asarray(theta)))
    lam = np.asarray(L(np.maximum(xo[0], 1.0)))
    f0 = jax.jit(lambda l, pp: law.simulate(l, full_j, pp, 1, STEPS)[0])
    for _ in range(4):
        m0 = np.asarray(f0(jnp.asarray(lam.T), p)).T
        lam = lam * np.where(m0 > 30, xo[0] / np.maximum(m0, 1.0), 1.0)
    x0 = np.transpose(np.asarray(fa(jnp.asarray(lam.T), p)), (0, 2, 1))
    mi = np.diff(np.r_[zero, x0], axis=0)
    r = ((Xi - mi) / (0.005 * np.maximum(np.abs(Xi), 300.0)))[1:][:, rsel]
    return np.clip(r, -30, 30).ravel()


fa = jax.jit(lambda l, pp: law.simulate(l, full_j, pp, K, STEPS))
lo = np.log([0.002, 0.0003, 57e3, 0.3])
hi = np.log([0.5, 0.3, 95e3, 4.0])
for st in ([0.0104, 0.0015, 75260, 1.73], [0.03, 0.015, 65e3, 1.0]):
    f = least_squares(
        abs_resid, np.log(st), bounds=(lo, hi), diff_step=0.02, max_nfev=15, x_scale=0.3
    )
    print(
        'fit to WASP-39 absolute ramps from',
        st,
        ': h %.4f beta %.4f Q_F %.0f gamma %.2f' % tuple(np.exp(f.x)),
        f'; rms {f.fun.std():.2f}, median |z| {np.median(np.abs(f.fun)):.2f} (0.5%% floor units)',
        flush=True,
    )
    evaluate(f.x, 'after fit to absolute WASP-39')
