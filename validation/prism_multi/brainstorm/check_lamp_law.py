"""Own curve from the lamp ramps, against the CRDS files.
1. Own curve from the interior of the slit image: L(x) = x + e2 x^2 + ... + e5 x^5 = lambda t + b
   (linear regression; per-pixel lambda and b projected out), with 0024 and 0022 for comparison.
The sharing law is fitted in check_lamp_test.py, in the linearised domain.
"""

import os, numpy as np
from astropy.io import fits

T = 'runs/prism_multi/brainstorm/'
CRDS = os.path.expanduser('~/crds_cache/references/jwst/nirspec')
d = np.load(T + 'lamp_meds.npz')
lit = d['lit']
pix = np.argwhere(lit)
SC = 6e4


def own_curve(m, deg=5):
    K = m.shape[0]
    t = np.arange(K) + 1.0
    r = (m[10] - m[0]) / 10
    X = m - m[0] + r
    A = np.stack([t, np.ones(K)], 1)
    P = np.eye(K) - A @ np.linalg.pinv(A)
    ATA, ATy = np.zeros((deg - 1, deg - 1)), np.zeros(deg - 1)
    for i, j in pix:
        x = X[:, i, j] / SC
        Z = np.stack([x**n for n in range(2, deg + 1)], 1)
        PZ, Py = P @ Z, P @ x
        ATA += PZ.T @ PZ
        ATy += PZ.T @ Py
    return np.linalg.solve(ATA, -ATy)  # e_n: L(x)/SC = x + sum e_n x^n


curves = {k: own_curve(d[k]) for k in ('2024', '2025', '2026')}
e_all = np.mean([curves[k] for k in curves], axis=0)
for k, e in curves.items():
    print('own curve', k, np.round(e, 4))
grid_x = np.linspace(0, 1.05, 2201)


def Lpoly(x, e):
    return x + sum(c * x ** (n + 2) for n, c in enumerate(e))


def rec_over_lin(e, x):
    return x / Lpoly(x, e)


l24 = fits.getdata(f'{CRDS}/jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)[
    :, 64:96, 1024:1536
]
l22 = fits.getdata(f'{CRDS}/jwst_nirspec_linearity_0022.fits', 'COEFFS').astype(float)[
    :, 958:990, 1024:1536
]


def crds_ratio(l, xdn):
    out = []
    for i, j in pix[::5]:
        c = l[:, i, j]
        q = sum(c[k] * xdn**k for k in range(1, len(c))) / c[1]
        out.append(xdn / q)
    return np.median(out)


print('recorded/linear at X: lamp mean, each epoch, CRDS 0024, 0022')
for xdn in (5e3, 10e3, 20e3, 30e3, 40e3, 46e3, 50e3, 55e3):
    x = xdn / SC
    print(
        f' {xdn / 1e3:4.0f} kDN  lamp {rec_over_lin(e_all, x):.4f}  '
            f'({" ".join(f"{rec_over_lin(curves[k], x):.4f}" for k in curves)})  0024 '
                f'{crds_ratio(l24, xdn):.4f}  0022 {crds_ratio(l22, xdn):.4f}'
        + ('   (lamp extrapolated)' if xdn > 46e3 else '')
    )
np.save(T + 'lamp_own_curve.npy', e_all)


# inverse g on a table
def make_g(e):
    lx = Lpoly(grid_x, e)
    return lambda s: np.interp(s / SC, lx, grid_x) * SC


g = make_g(e_all)
L = lambda x: Lpoly(x / SC, e_all) * SC
