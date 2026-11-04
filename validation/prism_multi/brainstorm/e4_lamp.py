"""E4 of cloude_brainstorming.md: final own curve from all lamp exposures. Joint regression of
FLAT5 (110 groups, three epochs) and FLAT4 (two reads, six epochs, stellar rates) for one curve
L(x) = x + sum_n e_n x^n/SC^(n-1); then its stability with time and wavelength, and its effect
on the flatness of stellar column sums. Run from validation/ (reads downloaded files; use -I).
"""

import os, json, urllib.request

import numpy as np
from astropy.io import fits
from scipy.optimize import minimize_scalar

B = 'runs/prism_multi/brainstorm/'
LAMP = B + 'lamp'
CR = os.path.expanduser('~/crds_cache/references/jwst/nirspec')
URL = 'https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/'
SC = 6e4
FLAT5 = {
    '2024': 'jw06647001001_01202_00001',
    '2025': 'jw09275001001_01202_00001',
    '2026': 'jw12554001001_01202_00001',
}
FLAT4 = {
    '2022a': 'jw01123001001_02109_00001',
    '2022b': 'jw01486001001_01202_00001',
    '2023': 'jw04458001001_02102_00001',
    '2024': 'jw06647001001_01203_00001',
    '2025': 'jw09275001001_01203_00001',
    '2026': 'jw12554001001_01203_00001',
}
DEG = 6
ROWS = np.arange(10, 20)


def get(fs):
    p = f'{LAMP}/{fs}.fits'
    if not os.path.exists(p):
        urllib.request.urlretrieve(URL + f'{fs}_nrs1_uncal.fits', p)
    return p


sb = fits.getdata(f'{CR}/jwst_nirspec_superbias_0299.fits', 'SCI').astype(np.float32)
f4 = {}
for k, fs in FLAT4.items():
    c = fits.getdata(get(fs), 'SCI').astype(np.float32)
    m = np.median(c, axis=0) - sb
    m -= np.median(m[:, list(range(0, 4)) + list(range(28, 32))], axis=1, keepdims=True)
    f4[k] = m
    print('FLAT4', k, c.shape, 'peak read 1', np.percentile(m[1][ROWS], 99.9).round(), flush=True)
f5 = {}
for k, fs in FLAT5.items():
    f5[k] = np.median(fits.getdata(get(fs), 'SCI').astype(np.float32), axis=0)

lit = np.load(B + 'lamp_meds.npz')['lit']
pix = np.argwhere(lit)
K = 110
t = np.arange(K) + 1.0
A = np.stack([t, np.ones(K)], 1)
PROJ = np.eye(K) - A @ np.linalg.pinv(A)


def normal_f5(m, sigma=3.0):
    r = (m[10] - m[0]) / 10
    X = (m - m[0] + r) / SC
    n = DEG - 1
    ata, aty = np.zeros((n, n)), np.zeros(n)
    for i, j in pix:
        x = X[:, i, j]
        Z = np.stack([x**p for p in range(2, DEG + 1)], 1)
        pz, py = PROJ @ Z, PROJ @ x
        ata += pz.T @ pz / (sigma / SC) ** 2
        aty += pz.T @ py / (sigma / SC) ** 2
    return ata, aty


def f4_arrays(m, xmin=800.0):
    x0, x1 = m[0][ROWS], m[1][ROWS]
    ok = (x0 > xmin) & (x1 < 5.2e4) & (x1 > x0)
    return x0[ok] / SC, x1[ok] / SC


def normal_f4(x0, x1, r, sigma_rel=2.5e-4):
    """L(x1) - r L(x0) = 0; noise: photon, 500 integrations."""
    sig = np.sqrt((x1 * SC / 1.4) / 500 * np.pi / 2 + 3.0**2) / SC
    Z = np.stack([x1**p - r * x0**p for p in range(2, DEG + 1)], 1) / sig[:, None]
    y = (x1 - r * x0) / sig
    return Z.T @ Z, Z.T @ y


def solve(tau, keys4=None, keys5=None, details=False):
    r = (2 + tau) / (1 + tau)
    ata5 = sum(n5[k][0] for k in (keys5 or n5))
    aty5 = sum(n5[k][1] for k in (keys5 or n5))
    ata, aty = ata5.copy(), aty5.copy()
    for k in keys4 if keys4 is not None else arrays4:
        a, b = normal_f4(*arrays4[k], r)
        ata += a
        aty += b
    # small ridge: the highest powers are nearly degenerate
    e = np.linalg.solve(ata + 1e-8 * np.diag(np.diag(ata)), -aty)
    return e


def L(u, e):
    return u + sum(c * u ** (n + 2) for n, c in enumerate(e))


def cost_tau(tau, keys4=None):
    e = solve(tau, keys4)
    r = (2 + tau) / (1 + tau)
    c = 0.0
    for k in keys4 if keys4 is not None else arrays4:
        x0, x1 = arrays4[k]
        sig = np.sqrt((x1 * SC / 1.4) / 500 * np.pi / 2 + 9.0) / SC
        c += np.sum(((L(x1, e) - r * L(x0, e)) / sig) ** 2)
    return c


n5 = {k: normal_f5(f5[k]) for k in f5}
arrays4 = {k: f4_arrays(f4[k]) for k in f4}
fit = minimize_scalar(cost_tau, bounds=(-0.05, 0.05), method='bounded')
tau = fit.x
e = solve(tau)
np.save(B + 'lamp_own_curve_joint.npy', e)
print('joint: tau', round(tau, 4), 'e', np.round(e, 4).tolist())
for x in (5e3, 10e3, 20e3, 30e3, 40e3, 46e3, 50e3):
    print(f'  recorded/linear at {x / 1e3:.0f} kDN: {x / SC / L(x / SC, e):.4f}')
# FLAT5-only residual: epochs against the joint curve; FLAT4 per epoch and per column band
print('FLAT4: measured read 1 / read 0 minus curve, percent, per epoch and first-read bin (kDN)')
bins = [(1, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28)]
r = (2 + tau) / (1 + tau)
gu = np.linspace(0, 1.2, 4001)
lu = L(gu, e)
for k in f4:
    x0, x1 = arrays4[k]
    pred = np.interp(r * L(x0, e), lu, gu) / x0
    d = 100 * (x1 / x0 - pred) / pred
    print(
        f'  {k:6s} '
        + ' '.join(
            f'{np.median(d[(x0 * 60 >= a) & (x0 * 60 < b)]):+6.3f}'
            if ((x0 * 60 >= a) & (x0 * 60 < b)).sum() > 8
            else '   -  '
            for a, b in bins
        )
    )
print('FLAT4 2025 per column band (wavelength dependence), same quantity:')
spec = np.load('runs/wasp39/prism/spec_trunccrds_seg001.npz')
m = f4['2025']
for c0, c1 in ((95, 110), (110, 125), (125, 150), (150, 180), (180, 220), (220, 280), (280, 340)):
    ii = np.nonzero((spec['x'] >= c0) & (spec['x'] < c1))[0]
    wl = (spec['wavelengths'][ii].min(), spec['wavelengths'][ii].max())
    x0, x1 = m[0][ROWS][:, c0:c1].ravel() / SC, m[1][ROWS][:, c0:c1].ravel() / SC
    ok = (x0 * 60 > 1) & (x1 < 5.2e4 / SC)
    x0, x1 = x0[ok], x1[ok]
    pred = np.interp(r * L(x0, e), lu, gu) / x0
    d = 100 * (x1 / x0 - pred) / pred
    print(
        f'  cols {c0}-{c1} ({wl[0]:.2f}-{wl[1]:.2f} um): '
        + ' '.join(
            f'{np.median(d[(x0 * 60 >= a) & (x0 * 60 < b)]):+6.3f}'
            if ((x0 * 60 >= a) & (x0 * 60 < b)).sum() > 8
            else '   -  '
            for a, b in bins
        )
    )
# flatness of stellar sums with the old and the new curve
meds = np.load(B + 'meds.npz')
rows, cols = meds['rows'], meds['cols']
old = np.load(B + 'lamp_own_curve.npy')
for name, cur in (('FLAT5 curve', old), ('joint curve', e)):
    print('stellar column-sum rate, no pixel fills, reads 1+ relative to read 1:', name)
    for vis in ('wasp39', 'trappist1a', 'teegarden', 'kepler167', 'wd0145'):
        x = meds[vis]
        sel = (x[-1].max(0) > 3e4) & (x[-1].max(0) < 5e4) & (cols > 60) & (cols < 175)
        q = L(np.maximum(x, 0.0) / SC, cur) * SC
        s = q[:, :, sel].sum(1)
        inc = np.diff(s, axis=0)
        print(
            f'  {vis:11s} n {sel.sum():3d} '
            + ' '.join(f'{np.median(inc[k] / inc[0]):.4f}' for k in range(min(inc.shape[0], 8)))
        )
