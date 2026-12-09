"""The response G(N) from the lamp ramps: one G for all pixels, fitted jointly with every pixel's light.

  X_pg = b_p + G(F_p g),  G(N) = N + sum_{k=2..6} a_k H_k(2N/70 kDN - 1)   (basis of pixel_phys.py)

All lit pixels (rows 9-20, columns 16-335) and groups of the FLAT5 lamp medians, fitted together by
Gauss-Newton with the per-pixel numbers (b, F) eliminated in closed form (Schur complement), run to
convergence. Stability: the three epochs separately, and two halves of the pixels. The lamps reach a
given charge only in some pixels; the number of pixels beyond each charge is reported, and G above the
charge reached by a few hundred pixels is extrapolation.
  python prism_multi/lamp_G_fit.py   (from validation/)
Output: runs/prism_multi/pixel/lamp_G.npz (a, G on a grid, coverage) and .txt
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, 'prism_multi')
import prism_colsum_lc as C  # noqa: E402

OUT = Path('runs/prism_multi/pixel')
NREF, NG = 7e4, 110
ROWS, COLS, DARK = np.arange(9, 21), np.arange(16, 336), np.arange(0, 5)
g = np.arange(1, NG + 1, dtype=float)
GRID = np.arange(0, 66.01e3, 2e3)


def cheb_H(x):
    T = [np.ones_like(x), x]
    for _ in range(5):
        T.append(2*x*T[-1] - T[-2])
    return np.stack([T[k] - (-1)**k - (-1)**(k - 1)*k**2*(x + 1) for k in range(2, 7)], -1)


def dcheb_H(x, e=1e-6):
    return (cheb_H(x + e) - cheb_H(x - e))/(2*e)


def fit(Y, iters=60):
    """Joint fit of G (a) and every pixel's b, F. Y: (pixels, groups)."""
    P = Y.shape[0]
    F = (Y[:, 9] - Y[:, 0])/9
    b = Y[:, 0] - F
    a = np.zeros(5)
    lam = 1e-3
    def resid(a, b, F):
        N = F[:, None]*g[None]
        return Y - b[:, None] - N - cheb_H(2*N/NREF - 1) @ a
    r = resid(a, b, F)
    chi = np.sum(r**2)
    for it in range(iters):
        N = F[:, None]*g[None]
        x = 2*N/NREF - 1
        H = cheb_H(x)                                   # (P, G, 5)
        dG = 1 + (2/NREF)*(dcheb_H(x) @ a)              # G'(N)
        Jl = np.stack([np.ones_like(N), dG*g[None]], -1)    # (P, G, 2): d/db, d/dF
        All = np.einsum('pgi,pgj->pij', Jl, Jl)
        All[:, [0, 1], [0, 1]] *= 1 + lam
        Alg = np.einsum('pgi,pgk->pik', Jl, H)          # (P, 2, 5)
        Agg = np.einsum('pgk,pgl->kl', H, H)*(1 + lam*np.eye(5))
        rl = np.einsum('pgi,pg->pi', Jl, r)
        rg = np.einsum('pgk,pg->k', H, r)
        Ainv = np.linalg.inv(All)
        S = Agg - np.einsum('pik,pij,pjl->kl', Alg, Ainv, Alg)
        rgs = rg - np.einsum('pik,pij,pj->k', Alg, Ainv, rl)
        da = np.linalg.solve(S, rgs)
        dl = np.einsum('pij,pj->pi', Ainv, rl - np.einsum('pik,k->pi', Alg, da))
        a1, b1, F1 = a + da, b + dl[:, 0], F + dl[:, 1]
        r1 = resid(a1, b1, F1)
        chi1 = np.sum(r1**2)
        if chi1 < chi:
            a, b, F, r, step = a1, b1, F1, r1, chi - chi1
            chi, lam = chi1, max(lam/3, 1e-9)
            if step < 1e-9*chi:
                break
        else:
            lam *= 10
    return a, F, b, np.sqrt(chi/r.size), it


def Gdev(a, N):
    return cheb_H(2*np.asarray(N)/NREF - 1) @ a


lm = np.load('runs/prism_multi/brainstorm/lamp_meds.npz')
Ys = []
for e in ('2024', '2025', '2026'):
    d = lm[e].astype(float)
    d = d - np.median(d[:, DARK], axis=1, keepdims=True)
    Y = d[:, ROWS][:, :, COLS].reshape(NG, -1).T
    Ys.append(Y[(Y[:, 9] - Y[:, 0]) > 360])
fits = {}
for name, Y in (('2024', Ys[0]), ('2025', Ys[1]), ('2026', Ys[2]), ('all, even pixels', np.concatenate(Ys)[::2]),
                ('all, odd pixels', np.concatenate(Ys)[1::2]), ('all', np.concatenate(Ys))):
    a, F, b, rms, it = fit(Y)
    fits[name] = (a, F)
    print(name, 'iterations', it, 'rms', round(rms, 2), flush=True)
a_all, F_all = fits['all']
reach = F_all*NG
L = C.own_curve('lamp')


def inv_lamp(Q):
    x = np.array(Q, float)
    for _ in range(40):
        x = x - (L(x) - Q)/((L(x + 1.) - L(x - 1.))/2.)
    return x


hk = {t: np.load(OUT/f'phys_{t}.npz')['h'][:5] for t in ('k1', 'S1') if (OUT/f'phys_{t}.npz').exists()}
lines = ['G(N) - N from the lamp ramps, one G for all pixels, joint Gauss-Newton fit (DN)',
         f'  {"N (kDN)":8s} {"pixels beyond":>13s} ' + ' '.join(f'{k:>16s}' for k in fits) + f' {"lamp curve":>11s} '
         + ' '.join(f'{k:>7s}' for k in hk)]
for N in (5e3, 10e3, 15e3, 20e3, 30e3, 40e3, 50e3, 60e3):
    lines.append(f'  {N/1e3:8.0f} {np.sum(reach > N):13d} ' + ' '.join(f'{Gdev(fits[k][0], N):16.0f}' for k in fits)
                 + f' {inv_lamp(N) - N:11.0f} ' + ' '.join(f'{Gdev(hk[k], N):7.0f}' for k in hk))
lines.append('  (the lamps reach a charge only in the pixels counted; beyond ~50 kDN G is extrapolated)')
txt = '\n'.join(lines)
print(txt)
(OUT/'lamp_G.txt').write_text(txt + '\n')
cov = np.array([np.sum(reach > N) for N in GRID])
np.savez(OUT/'lamp_G.npz', a=a_all, grid=GRID, G=GRID + Gdev(a_all, GRID), coverage=cov,
         a_epochs=np.stack([fits[k][0] for k in ('2024', '2025', '2026')]),
         a_halves=np.stack([fits[k][0] for k in ('all, even pixels', 'all, odd pixels')]))
