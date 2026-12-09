"""Per-pixel response from the lamp ramps, for pixel_phys.py (option gpix).

Each lit pixel has its own Chebyshev fit on the lamps (lamp_response_pixels.py, three epochs). Its
coefficients and absolute G - N are degenerate with the light, so only the shape is used:
  rho_i(n) = s_i(n)/s_glob(n) - 1,   s(n) = G'(n)/G'(1 kDN)       (relative slope against the global fit)
measured directly on the ramps (local slope over a 5-group window against the slope of groups 2-8, at the
counts reached, against the median of all pixels at the same counts), held at its last value beyond. The
three epochs are averaged and shrunk towards zero by the signal fraction at each charge,
k(n) = mean covariance between epochs / variance of the epoch mean over pixels (Wiener factor), so
noise is not written into the model. The median over pixels is removed (the shared G takes it).
The departure in counts, D_i(N) = int_0^N G'(n) rho_i(n) dn (G the lamp fit, lamp_G.npz), is
tabulated on the pixel_phys patch (rows 8-23, columns 90-125); unlit rows get D = 0.
  python prism_multi/lamp_pixel_response.py   (from validation/)
Output: runs/prism_multi/pixel/lamp_rpix.npz (grid, D (rows, cols, grid), k, rows, cols) and .txt
"""

from pathlib import Path

import numpy as np

OUT = Path('runs/prism_multi/pixel')
NREF = 7e4
z = np.load(OUT/'lamp_response.npz')
lrows, lcols, A, AG, reach = z['rows'], z['cols'], z['A'], z['a_global'], z['reach']
PROWS, PCOLS = np.arange(8, 24), np.arange(90, 126)
GRID = np.arange(0., 70.01e3, 1e3)
aG = np.load(OUT/'lamp_G.npz')['a']


def cheb_H(x):
    T = [np.ones_like(x), x]
    for _ in range(5):
        T.append(2*x*T[-1] - T[-2])
    return np.stack([T[k] - (-1)**k - (-1)**(k - 1)*k**2*(x + 1) for k in range(2, 7)], -1)


def slope(a, N):
    """G'(N) on the grid N for coefficient sets a (..., 5) -> (..., len(N))."""
    d = (cheb_H(2*(N + 25.)/NREF - 1) - cheb_H(2*(N - 25.)/NREF - 1))/50.      # (grid, 5)
    return 1 + a @ d.T


# relative slope measured directly on the ramps: local slope (5-group window) over the early slope
# (groups 2-8), at the counts reached; compared with all pixels at the same counts
lm = np.load('runs/prism_multi/brainstorm/lamp_meds.npz')
NL = len(lrows)*len(lcols)
NGR = 110
gg = np.arange(1, NGR + 1, dtype=float)
REL = np.full((3, NL, len(GRID)), np.nan)
for e, ep in enumerate(('2024', '2025', '2026')):
    d = lm[ep].astype(float)
    d = d - np.median(d[:, np.arange(0, 5)], axis=1, keepdims=True)
    Y = d[:, lrows][:, :, lcols].reshape(NGR, -1).T                       # (pixels, groups)
    s0 = np.polyfit(gg[1:8], Y[:, 1:8].T, 1)[0]
    W = 5
    loc = np.stack([np.polyfit(gg[g - 2:g + 3], Y[:, g - 2:g + 3].T, 1)[0] for g in range(2, NGR - 2)], 1)
    Qc = Y[:, 2:NGR - 2]
    for p in range(NL):
        if s0[p] < 40 or not np.all(np.diff(Qc[p]) > 0):
            continue
        rel = loc[p]/s0[p]
        ok = GRID <= Qc[p, -1]
        REL[e, p, ok] = np.interp(GRID[ok], Qc[p], rel)
med = np.nanmedian(REL, 1, keepdims=True)
RHO = REL/med - 1
i1 = int(np.searchsorted(GRID, 1e3))
for e in range(3):
    for p in range(NL):
        v = RHO[e, p]
        f = np.flatnonzero(np.isfinite(v))
        if len(f) == 0 or GRID[f[-1]] < 6e3:
            RHO[e, p] = np.nan
            continue
        v[f[-1] + 1:] = v[f[-1]]
        v[:max(f[0], i1) + 1] = 0.
        v[~np.isfinite(v)] = 0.
has = np.all(np.isfinite(RHO[..., -1]), 0)
R = RHO[:, has]
mean = R.mean(0)
cv = np.mean([np.mean((R[a] - R[a].mean(0))*(R[b] - R[b].mean(0)), 0) for a, b in ((0, 1), (1, 2), (0, 2))], 0)
var = np.var(mean, 0)
kfac = np.clip(np.where(var > 0, cv/np.maximum(var, 1e-30), 0.), 0., 1.)
rho = kfac[None]*(mean - np.median(mean, 0)[None])
# D_i(N) = int G'(n) rho_i(n) dn, trapezoid on the grid
gp = slope(aG[None], GRID)[0]
integrand = gp[None]*rho
Dl = np.concatenate([np.zeros((rho.shape[0], 1)), np.cumsum(0.5*(integrand[:, 1:] + integrand[:, :-1])*np.diff(GRID), 1)], 1)
D = np.zeros((len(PROWS), len(PCOLS), len(GRID)))
lr, lc = list(lrows), list(lcols)
idx_has = np.flatnonzero(has)
for q, p in enumerate(idx_has):
    r_, c_ = lrows[p // len(lcols)], lcols[p % len(lcols)]
    if r_ in PROWS and c_ in PCOLS:
        D[list(PROWS).index(r_), list(PCOLS).index(c_)] = Dl[q]
cover = np.zeros((len(PROWS), len(PCOLS)), bool)
reach_m = np.min([[np.nanmax(np.where(np.isfinite(REL[e, p]), GRID, np.nan)) if np.isfinite(REL[e, p]).any() else 0. for p in range(NL)] for e in range(3)], 0)
for p in idx_has:
    r_, c_ = lrows[p // len(lcols)], lcols[p % len(lcols)]
    if r_ in PROWS and c_ in PCOLS:
        cover[list(PROWS).index(r_), list(PCOLS).index(c_)] = True


def rsd(v):
    return 1.4826*np.median(np.abs(v - np.median(v)))


lines = ['per-pixel response from the lamps (shape only, shrunk to the repeatable part)',
         f'  lamp pixels with a usable fit in all epochs: {has.sum()} of {NL}; on the model patch: {cover.sum()} of {cover.size}',
         '  charge (kDN), signal fraction k, spread of the relative slope before/after shrinkage (%), '
         'spread of D on the patch (DN), median lamp reach of the patch pixels beyond it'
         ]
pr = np.array([reach_m[p] for p in idx_has if lrows[p // len(lcols)] in PROWS and lcols[p % len(lcols)] in PCOLS])
for N in (5e3, 10e3, 15e3, 20e3, 30e3, 40e3, 50e3, 60e3):
    k = int(np.searchsorted(GRID, N))
    lines.append(f'  {N/1e3:4.0f}  k {kfac[k]:.2f}  slope {rsd(mean[:, k])*100:.2f} -> {rsd(rho[:, k])*100:.2f}  '
                 f'D {rsd(D[cover][:, k]):6.1f}  ({np.sum(pr > N + 5e3)} of {len(pr)} reached)')
txt = '\n'.join(lines)
print(txt)
(OUT/'lamp_rpix.txt').write_text(txt + '\n')
np.savez(OUT/'lamp_rpix.npz', grid=GRID, D=D, k=kfac, rows=PROWS, cols=PCOLS, cover=cover)
