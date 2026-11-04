"""E10: fit the one-law model (prism_onelaw.py) to the slow PG 1057+719 ramps only, then test it
with nothing else fitted on what the ramps never saw: the response of WASP-39 b to its transit.
Run from validation/.
"""

import sys, json, time, glob

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import least_squares

sys.path.insert(0, 'prism_multi')
import prism_onelaw as O

B = 'runs/prism_multi/brainstorm/'
law = O.OneLaw()
cases = []
for f in sorted(glob.glob(B + 'slow/pg1057_*.npz')):
    m = np.load(f)['m'].astype(float)
    K, nr, nc = m.shape
    r0 = (m[6] - m[0]) / 6
    X = m - m[0] + r0
    peak_row = int(np.argmax(np.median(r0[6:27, 60:110], axis=1))) + 6
    rows = np.arange(peak_row - 6, peak_row + 7)
    cols = np.arange(70, 112)  # subarray columns 86-127
    x = X[:, rows][:, :, cols]
    # plateau per pixel where it plateaus, else a global level
    last = np.median(np.diff(m[-8:], axis=0), axis=0)[rows][:, cols]
    full = np.where((x[-1] > 50e3) & (last < 30.0), x[-1] + 20.0, 55400.0)
    every = 5
    obs = np.transpose(x[every - 1 :: every], (0, 2, 1))  # reads, cols, rows
    cases.append(
        dict(
            obs=jnp.asarray(obs),
            full=jnp.asarray(full.T),
            n=obs.shape[0],
            every=every,
            lam_ref=jnp.asarray(x[29].T),
        )
    )
print('cases', len(cases), cases[0]['obs'].shape, flush=True)


def model(theta, c):
    p = (jnp.exp(theta[0]), jnp.exp(theta[1]), jnp.exp(theta[2]), jnp.exp(theta[3]))
    lam = law.light(c['lam_ref'], 29, c['full'], p, 1, iterations=3)
    # per 5 raw reads, 5 steps
    return law.simulate(lam, c['full'], p, c['n'], c['every'], groups_per_read=float(c['every']))


for c_ in cases:
    c_['fn'] = jax.jit(
        lambda th, c=c_: model(th, {k: c[k] for k in ('full', 'n', 'every', 'lam_ref')})
    )


def residuals(theta):
    out = []
    for c in cases:
        x = np.asarray(c['fn'](jnp.asarray(theta)))
        d = np.diff(np.asarray(c['obs']) - x, axis=0)  # increment misfit over 5 reads
        inc_ = np.maximum(np.diff(np.asarray(c['obs']), axis=0), 5.0)
        sig = np.sqrt(
            2 * 2.5**2 + inc_ / 1.4 / 24 + (0.003 * inc_) ** 2
        )  # 0.3% floor: own-curve error
        r = d / sig
        out.append(np.clip(r, -30, 30).ravel())
    return np.concatenate(out)


theta0 = np.log([0.03, 0.015, 65e3, 1.0])
t0 = time.time()
r0 = residuals(theta0)
print(f'start rms {r0.std():.2f}; {time.time() - t0:.0f} s', flush=True)
lo = np.log([0.003, 0.0005, 57e3, 0.3])
hi = np.log([0.5, 0.3, 95e3, 4.0])
best = None
for start in (
    [0.03, 0.015, 65e3, 1.0],
    [0.1, 0.03, 62e3, 0.6],
    [0.02, 0.01, 75e3, 2.0],
    [0.2, 0.05, 60e3, 0.5],
):
    f = least_squares(
        residuals, np.log(start), bounds=(lo, hi), diff_step=0.02, max_nfev=20, x_scale=0.3
    )
    h_, b_, q_, g_ = np.exp(f.x)
    print(
        f'start {start}: h {h_:.4f} beta {b_:.4f} Q_F {q_:.0f} gamma {g_:.3f}; rms '
            f'{f.fun.std():.2f}, median |z| '
        f'{np.median(np.abs(f.fun)):.2f}; {time.time() - t0:.0f} s',
        flush=True,
    )
    if best is None or f.cost < best.cost:
        best = f
fit = best
h, beta, qf, gam = np.exp(fit.x)
print(
    f'best: implied a = 2 h gamma/Q_F = {1e6 * 2 * h * gam / qf:.2f}e-6 per DN; loss at a '
        f'wall beta/(2h + beta) = {beta / (2 * h + beta):.2f}'
)
np.save(B + 'onelaw_theta.npy', fit.x)


def compare(theta, label):
    print(label)
    gains, curves = [], []
    for c in cases:
        x = np.asarray(c['fn'](jnp.asarray(theta)))
        obs = np.asarray(c['obs'])
        for name, y in (('data', obs), ('model', x)):
            q = law_lin(y)
            d = np.diff(q, axis=0)  # per 5 reads
            nr = y.shape[2]
            core = 6
            out = []
            xb = np.arange(36e3, 56.1e3, 2e3)
            for j in range(y.shape[1]):
                if y[-1, j, core] < 54e3:
                    continue
                if name == 'model' and obs[-1, j, core] < 54e3:
                    continue
                lam = d[2:5, j, core].mean()
                row = []
                for lo in xb:
                    k = np.nonzero((y[1:, j, core] >= lo) & (y[1:, j, core] < lo + 2e3))[0]
                    row.append(
                        (
                            d[k, j, core].mean() / lam,
                            (
                                d[k, j, core - 1].mean()
                                + d[k, j, core + 1].mean()
                                - d[2:5, j, core - 1].mean()
                                - d[2:5, j, core + 1].mean()
                            )
                            / lam,
                            (
                                d[k, j, core - 2].mean()
                                + d[k, j, core + 2].mean()
                                - d[2:5, j, core - 2].mean()
                                - d[2:5, j, core + 2].mean()
                            )
                            / lam,
                        )
                        if len(k)
                        else (np.nan,) * 3
                    )
                out.append(row)
            curves.append((name, np.array(out)))
    for name in ('data', 'model'):
        a = [v for n, v in curves if n == name and len(v)]
        if not a:
            print('  no filled columns for', name)
            continue
        a = np.concatenate(a)
        med = np.nanmedian(a, axis=0)
        print(f'  {name:6s} own  ' + ' '.join(f'{v:6.3f}' for v in med[:, 0]))
        print(f'         +-1  ' + ' '.join(f'{v:6.3f}' for v in med[:, 1]))
        print(f'         +-2  ' + ' '.join(f'{v:6.3f}' for v in med[:, 2]))


e_ = np.load(O.CURVE)
law_lin = lambda y: (y / O.SC + sum(c * (y / O.SC) ** (n + 2) for n, c in enumerate(e_))) * O.SC
print('counts bins (kDN): ' + ' '.join(f'{v / 1e3:6.0f}' for v in np.arange(36e3, 56.1e3, 2e3)))
compare(fit.x, 'best fit')
compare(np.log([0.03, 0.015, 65e3, 1.0]), 'hand estimate h 0.03, beta 0.015, Q_F 65k, gamma 1')
