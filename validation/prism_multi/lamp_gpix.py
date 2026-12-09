"""Per-pixel departure of the response from the shared G, measured on the lamp ramps below 20 kDN.

Each pixel of the model patch gets G_i(N) = G(N) + d2_i (N/20 kDN)^2 + d3_i (N/20 kDN)^3, with G the
shared response of a science fit (held fixed) and d2, d3 the pixel's own curvature (zero value and
slope at N = 0, so they do not trade against the light the way a free curve does). Per pixel and lamp
epoch (FLAT5, 2024/2025/2026), on the groups whose charge stays below 20 kDN:

  X_g = b + G(F g) + d2 (F g/20 kDN)^2 + d3 (F g/20 kDN)^3     (b, d2, d3 linear; F by 1-D search)

The errors of (d2, d3) are scaled so that the differences between epochs are consistent with them;
the three epochs are combined; the median over pixels is removed (the shared G of the science fit takes
the common part). Pixels the lamp does not light keep no measurement (has = False).
  python prism_multi/lamp_gpix.py <incoming or phys tag> [nmax]   (from validation/; nmax in kDN, default 20)
Output: runs/prism_multi/pixel/lamp_gpix_<tag>.npz (mean, cov, has) and .txt
"""

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

TAG = sys.argv[1]
NMAX = float(sys.argv[2])*1e3 if len(sys.argv) > 2 else 2e4
OUT = Path('runs/prism_multi/pixel')
NREF, NG, SC = 7e4, 110, 2e4
EPOCHS = ('2024', '2025', '2026')
DARK = np.arange(0, 5)
src = OUT/(f'in_{TAG}.npz' if (OUT/f'in_{TAG}.npz').exists() else f'phys_{TAG}.npz')
zs = np.load(src)
a_glob = zs['h'][:5]
rows, cols = zs['rows'], zs['cols']
g = np.arange(1, NG + 1, dtype=float)


def cheb_H(x):
    T = [np.ones_like(x), x]
    for _ in range(5):
        T.append(2*x*T[-1] - T[-2])
    return np.stack([T[k] - (-1)**k - (-1)**(k - 1)*k**2*(x + 1) for k in range(2, 7)], -1)


def G(N):
    return N + cheb_H(2*N/NREF - 1) @ a_glob


def fit(y):
    F0 = (y[9] - y[0])/9
    if F0 < 40:
        return None

    def sol(F):
        N = F*g
        use = N < NMAX
        if use.sum() < 12:
            return np.inf, None
        A = np.c_[np.ones(use.sum()), (N[use]/SC)**2, (N[use]/SC)**3]
        r0 = y[use] - G(N[use])
        p, *_ = np.linalg.lstsq(A, r0, rcond=None)
        r = r0 - A @ p
        return np.sum(r**2)/use.sum(), (p, A, r)
    F = minimize_scalar(lambda F: sol(F)[0], bounds=(0.85*F0, 1.15*F0), method='bounded',
                        options=dict(xatol=1e-4*F0)).x
    s, out = sol(F)
    if not np.isfinite(s):                                # too few groups below the charge limit
        return None
    p, A, r = out
    cov = np.sum(r**2)/(len(r) - 4)*np.linalg.inv(A.T @ A)[1:, 1:]
    return p[1:], cov, F*NG


lm = np.load('runs/prism_multi/brainstorm/lamp_meds.npz')
NR, NC = len(rows), len(cols)
D = np.full((3, NR, NC, 2), np.nan)
CV = np.full((3, NR, NC, 2, 2), np.nan)
for e_i, e in enumerate(EPOCHS):
    d = lm[e].astype(float)
    d = d - np.median(d[:, DARK], axis=1, keepdims=True)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            f = fit(d[:, r, c])
            if f is not None:
                D[e_i, i, j], CV[e_i, i, j] = f[0], f[1]
# error scale from the epoch-to-epoch differences
z = []
for a, b in ((0, 1), (1, 2), (0, 2)):
    dd = D[a] - D[b]
    for k in range(2):
        z.append((dd[..., k]/np.sqrt(CV[a][..., k, k] + CV[b][..., k, k])).ravel())
z = np.concatenate(z)
z = z[np.isfinite(z)]
scale = 1.4826*np.median(np.abs(z - np.median(z)))
CV = CV*scale**2
# combine the epochs (inverse covariance)
has = np.all(np.isfinite(D[..., 0]), axis=0)
mean = np.zeros((NR, NC, 2))
cov = np.zeros((NR, NC, 2, 2))
for i in range(NR):
    for j in range(NC):
        if has[i, j]:
            W = sum(np.linalg.inv(CV[e][i, j]) for e in range(3))
            cov[i, j] = np.linalg.inv(W)
            mean[i, j] = cov[i, j] @ sum(np.linalg.inv(CV[e][i, j]) @ D[e][i, j] for e in range(3))
med = np.median(mean[has], axis=0)
mean[has] -= med
mean[~has] = 0.
cov[~has] = np.diag([200.**2, 200.**2])
sig = np.sqrt(np.stack([cov[..., 0, 0], cov[..., 1, 1]], -1))
dev20 = mean.sum(-1)                                   # departure at 20 kDN
sd20 = np.sqrt(cov[..., 0, 0] + cov[..., 1, 1] + 2*cov[..., 0, 1])


def rsd(v):
    v = v[np.isfinite(v)]
    return 1.4826*np.median(np.abs(v - np.median(v)))


lines = [f'per-pixel response departure from the shared G of {src.name}, lamp groups below {NMAX/1e3:.0f} kDN',
         f'  pixels with a lamp measurement: {has.sum()} of {has.size} (rows '
         f'{rows[has.any(1)].min()}-{rows[has.any(1)].max()})',
         f'  error scale from the epoch differences: x{scale:.2f} on the formal errors',
         f'  common part removed (median over pixels): d2 {med[0]:+.1f} DN, d3 {med[1]:+.1f} DN '
         f'(G at 20 kDN off by {med.sum():+.1f} DN for the lamps)',
         f'  departure at 20 kDN, d2 + d3: spread over pixels {rsd(dev20[has]):.1f} DN, median error {np.median(sd20[has]):.1f} DN, '
         f'pixels beyond 3 sigma {np.sum(np.abs(dev20[has]) > 3*sd20[has])} of {has.sum()}',
         f'  d2: spread {rsd(mean[has][:, 0]):.1f}, median error {np.median(sig[has][:, 0]):.1f} DN; '
         f'd3: spread {rsd(mean[has][:, 1]):.1f}, median error {np.median(sig[has][:, 1]):.1f} DN']
txt = '\n'.join(lines)
print(txt)
(OUT/f'lamp_gpix_{TAG}.txt').write_text(txt + '\n')
np.savez(OUT/f'lamp_gpix_{TAG}.npz', mean=mean, cov=cov, has=has, rows=rows, cols=cols, nmax=NMAX, scale=scale,
         median_removed=med, per_epoch=D)
