"""E10: reads after a fill, with a simple law measured off the transit. One dimension per column: a
pixel keeps (1 - s(Q)) of what arrives, s = exp(-(F - X)/ell); what it refuses goes to rows +-1,
a fraction beta lost (charge reaching a full pixel moves on, so it walks along a saturated
stretch); charge also crosses boundaries as a (Q_p - Q_q)(lam_p + lam_q)/2. Recorded X = g(Q),
lamp curve. Light from read 0. Nothing here is fitted to the transit: a from the lamps, ell and
beta from PG 1057+719 (or scanned). Response against the real in-minus-out WASP-39 b difference,
by state and in depth against SOSS. Run from validation/.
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


def evaluate(a, ell, beta, label):
    lam = L(np.maximum(xo[0], 1.0)) / (1 - 0.005)
    for _ in range(5):
        m0 = simulate(lam, full, a, ell, beta, K=1, steps=60)[0]
        lam = lam * np.where(m0 > 30, xo[0] / np.maximum(m0, 1.0), 1.0)
    x0 = simulate(lam, full, a, ell, beta, K=K)
    x1 = simulate(lam * (1 - 0.0225), full, a, ell, beta, K=K)
    J = (x0 - x1) / 0.0225
    Ji = np.diff(np.r_[zero, J], axis=0)
    mi = np.diff(np.r_[zero, x0], axis=0)
    dep_col = np.full(len(wl), np.nan)
    for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        dep_col[(wl >= lo) & (wl < hi)] = truth[b, 0]
    print(f'--- {label}: absolute median |miss|/increment, later reads, rows +-5: ', end='')
    later = (
        np.r_[np.zeros((1,) + pl.shape[1:], bool), np.ones((K - 1,) + pl.shape[1:], bool)]
        & rsel[None, :, None]
    )
    print(f'{100 * np.median(np.abs((Xi - mi) / np.maximum(np.abs(mi), 200.0))[later]):.2f}%')
    D = np.broadcast_to(dep_col[None, None], yi.shape)
    for name, st in states.items():
        m = st & rsel[None, :, None] & np.isfinite(D) & (np.abs(Ji) > 300)
        w = 1 / var[m]
        pred = D[m] * Ji[m]
        z = (yi[m] - pred) / np.sqrt(var[m])
        print(
            f'     {name:34s} n {m.sum():4d} ratio '
                f'{(w * yi[m] * pred).sum() / (w * pred * pred).sum():6.3f} '
            f'median |miss|/response {100 * np.median(np.abs((yi[m] - pred) / pred)):5.1f}%'
        )
    # depth from column sums of the response, reads up to the last, per bin
    for reads, nm in ((K, 'all reads'),):
        ds = []
        for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            c_ = (wl >= lo) & (wl < hi)
            if not c_.any():
                ds.append(np.nan)
                continue
            jj = Ji[:reads][:, rsel][:, :, c_].ravel()
            yy = yi[:reads][:, rsel][:, :, c_].ravel()
            vv = var[:reads][:, rsel][:, :, c_].ravel()
            ds.append((jj * yy / vv).sum() / (jj * jj / vv).sum())
        ds = np.array(ds)
        k = np.isfinite(ds) & np.isfinite(truth[:, 0])
        r = 1e6 * (ds[k] - truth[k, 0])
        w0 = 0.5 * (edges[:-1] + edges[1:])[k]
        cu = r - np.polyval(np.polyfit(w0, r, 3), w0)
        print(
            f'     pixel filter, {nm}: depth - SOSS(no LD scaling) mean {r.mean():6.0f} rms '
                f'{r.std():5.0f} about cubic {cu.std():5.0f}',
            flush=True,
        )
    return x0, J


for a, ell, beta in (
    (2.1e-6, 1500.0, 0.20),
    (1.15e-6, 1500.0, 0.20),
    (2.1e-6, 1000.0, 0.20),
    (2.1e-6, 1500.0, 0.30),
    (1.5e-6, 1200.0, 0.25),
):
    evaluate(a, ell, beta, f'a {a * 1e6:.2f}e-6, ell {ell:.0f}, beta {beta:.2f}')
