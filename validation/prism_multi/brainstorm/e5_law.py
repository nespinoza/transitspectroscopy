"""E5 of cloude_brainstorming.md: the slit-edge sharing coefficient against wavelength and rate, the
FLAT5 own curve against FLAT4 per band, and capacitive coupling from hot pixels in the dark rows of
the lamp exposures (all directions, no light). Run from validation/ with -I.
"""

import os

import numpy as np
from astropy.io import fits
from scipy.optimize import least_squares, brentq

B = 'runs/prism_multi/brainstorm/'
LAMP = B + 'lamp'
CR = os.path.expanduser('~/crds_cache/references/jwst/nirspec')
SC = 6e4
e = np.load(B + 'lamp_own_curve.npy')
L = lambda x: (x / SC + sum(c * (x / SC) ** (n + 2) for n, c in enumerate(e))) * SC
gu = np.linspace(0, 1.2, 4001)
lu = gu + sum(c * gu ** (n + 2) for n, c in enumerate(e))
g = lambda s: np.interp(s / SC, lu, gu) * SC
d = np.load(B + 'lamp_meds.npz')
m5 = np.mean([d[k] for k in ('2024', '2025', '2026')], axis=0)
K = m5.shape[0]
t = np.arange(K) + 1.0
rate0 = (m5[10] - m5[0]) / 10
q5 = L(np.maximum(m5 - m5[0] + rate0, 0.0))
tb = [(5, 25), (25, 45), (45, 65), (65, 85), (85, 109)]
rows_e = np.array([5, 6, 7, 8, 9, 20, 21, 22, 23, 24])
spec = np.load('runs/wasp39/prism/spec_trunccrds_seg001.npz')


def wl_of(c):
    i = np.nonzero(spec['x'] == c)[0]
    return float(spec['wavelengths'][i[0]]) if len(i) else np.nan


def fit_edge(cols):
    obs = np.array(
        [[np.median((q5[b, i, cols] - q5[a, i, cols]) / (b - a)) for a, b in tb] for i in range(32)]
    )

    def model(p):
        a1, a2 = p[0] * 1e-6, p[1] * 1e-7
        lam = obs[:, 0].copy()
        for _ in range(4):
            Q = lam[None] * t[:, None]
            Q2 = Q**2
            S = (
                Q
                - a1 / 4 * (2 * Q2 - np.roll(Q2, 1, 1) - np.roll(Q2, -1, 1))
                - a2 / 4 * (2 * Q2 - np.roll(Q2, 2, 1) - np.roll(Q2, -2, 1))
            )
            mod = np.array([[(S[b, i] - S[a, i]) / (b - a) for a, b in tb] for i in range(32)])
            lam = lam * np.where(mod[:, 0] > 1, obs[:, 0] / np.maximum(mod[:, 0], 1e-3), 1.0)
        return mod

    f = least_squares(lambda p: (model(p) - obs)[rows_e].ravel(), [2.0, 1.0], diff_step=0.05)
    J = f.jac
    cov = np.linalg.inv(J.T @ J) * np.mean(f.fun**2)
    return f.x[0], np.sqrt(cov[0, 0]), f.x[1] / 10, np.sqrt(cov[1, 1]) / 10, f.fun.std()


print('slit edge, slow lamp, per column band: a1 (1e-6/DN), a2 (1e-6/DN), residual')
interior = np.median(rate0[9:21], axis=0)
for c0, c1 in ((100, 118), (118, 135), (135, 150), (150, 170), (170, 195), (195, 230)):
    cols = np.arange(c0, c1)
    a1, s1, a2, s2, res = fit_edge(cols)
    print(
        f'  cols {c0}-{c1} ({wl_of(c0):.2f}-{wl_of(c1):.2f} um, rate '
            f'{np.median(interior[cols]):.0f}): '
        f'a1 {a1:.2f} +- {s1:.2f}, a2 {a2:.2f} +- {s2:.2f}, residual {res:.2f}'
    )

# fast lamp: edges with two reads. In the linearised domain q1/q0 = (2 + tau)/(1 + tau) for a pixel
# with no transfer; with the law, S(t) = lam t - (a/4)(sum of Q^2 differences) t^2.
sb = fits.getdata(f'{CR}/jwst_nirspec_superbias_0299.fits', 'SCI').astype(np.float32)
print('slit edge, fast lamp: a1 from rows 7, 8, 21, 22, 23, per epoch')
for fs in ('jw09275001001_01203_00001', 'jw12554001001_01203_00001', 'jw06647001001_01203_00001'):
    c = fits.getdata(f'{LAMP}/{fs}.fits', 'SCI').astype(np.float32)
    m = np.median(c, axis=0) - sb
    m -= np.median(m[:, list(range(0, 4)) + list(range(28, 32))], axis=1, keepdims=True)
    x0, x1 = m[0], m[1]
    use = (np.median(x0[9:21], axis=0) > 12e3) & (np.median(x0[9:21], axis=0) < 24e3)
    use[:100] = False
    cols = np.nonzero(use)[0]
    q0, q1 = np.median(L(x0)[:, cols], axis=1), np.median(L(x1)[:, cols], axis=1)
    rint = np.median((q1 / q0)[11:19])  # interior: tau and the own curve's remaining error

    def resid(p):
        a = p[0] * 1e-6
        lam = q0.copy()
        for _ in range(5):
            Q = lam
            s0 = Q - a / 4 * (2 * Q**2 - np.roll(Q**2, 1) - np.roll(Q**2, -1))
            lam = lam * np.where(s0 > 50, q0 / np.maximum(s0, 1.0), 1.0)
        Q0, Q1 = lam, rint * lam
        s1 = Q1 - a / 4 * (2 * Q1**2 - np.roll(Q1**2, 1) - np.roll(Q1**2, -1))
        return (s1 - q1)[[7, 8, 21, 22, 23]]

    f = least_squares(resid, [2.0], diff_step=0.05)
    print(
        f'  {fs[:7]}: {len(cols)} columns, interior q1/q0 {rint:.4f}; a1 {f.x[0]:.2f}e-6, '
            f'residuals '
        f'{np.round(f.fun).astype(int).tolist()} DN, without '
            f'{np.round(resid([0.0])).astype(int).tolist()}'
    )

# hot pixels in dark rows of FLAT5: capacitive coupling
print('hot pixels in the unlit rows: excess per neighbour over the hot pixel signal')
vals = {'h': [], 'v': [], 'd': []}
for k in ('2024', '2025', '2026'):
    m = d[k]
    s = (m[-1] - m[5]) / (K - 6)
    dark = np.r_[1:4, 27:30]  # away from the lit rows and the edges
    for i in dark:
        for j in range(4, 508):
            if s[i, j] < 15 or s[i, j] > 480:
                continue
            ring = np.r_[s[i, j - 3 : j - 1], s[i, j + 2 : j + 4]]
            bg = np.median(ring)
            if abs(bg) > 2:
                continue
            nb = s[i - 1 : i + 2, j - 1 : j + 2] - bg
            frac = nb / (s[i, j] - bg)
            vals['h'].append((frac[1, 0] + frac[1, 2]) / 2)
            vals['v'].append((frac[0, 1] + frac[2, 1]) / 2)
            vals['d'].append((frac[0, 0] + frac[0, 2] + frac[2, 0] + frac[2, 2]) / 4)
for k, v in vals.items():
    v = np.array(v)
    print(
        f'  {k}: n {len(v)}, median {100 * np.median(v):.3f}%, +- '
            f'{100 * 1.2533 * 1.4826 * np.median(np.abs(v - np.median(v))) / np.sqrt(len(v)):.3f}%'
    )
