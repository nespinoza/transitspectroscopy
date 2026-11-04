"""Per-pixel departure from the shared own curve, from the lamp median ramps of three epochs: a second
and third power of the charge, fitted per pixel against a straight line in the linearised domain. Reports
how far the lamp reaches, epoch-to-epoch repeatability, and saves the coefficients.
Run from validation/. Output: runs/prism_multi/brainstorm/lamp_pixel_curves.npz
"""

import numpy as np

T = 'runs/prism_multi/brainstorm/'
d = np.load(T + 'lamp_meds.npz')
e = np.load(T + 'lamp_own_curve.npy')
SC = 6e4
L = lambda x: (x / SC + sum(c * (x / SC) ** (n + 2) for n, c in enumerate(e))) * SC
EPOCHS = ('2024', '2025', '2026')
K, NR, NC = d['2024'].shape


def fit(m, skip=3):
    """a, b (DN at u = 1) per pixel, rate, reach (DN), rms about the fit."""
    rate0 = (m[10] - m[0]) / 10
    x = np.maximum(m - m[0] + rate0, 0.0)
    y = L(x)
    t = np.arange(K, dtype=float)
    out = np.full((4, NR, NC), np.nan)
    for r in range(NR):
        for c in range(NC):
            if rate0[r, c] < 100:
                continue
            u = x[skip:, r, c] / SC
            A = np.c_[np.ones(K - skip), t[skip:], u**2 * SC, u**3 * SC]
            co = np.linalg.lstsq(A, y[skip:, r, c], rcond=None)[0]
            out[:, r, c] = -co[2], -co[3], x[-1, r, c], np.std(y[skip:, r, c] - A @ co)
    return out


fits = np.stack([fit(d[k].astype(float)) for k in EPOCHS])
mean_fit = fit(np.mean([d[k] for k in EPOCHS], axis=0).astype(float))
rows = np.arange(10, 21)
cols = np.arange(85, 150)
sel = np.ix_(rows, cols)
reach = mean_fit[2][sel]
print(
    f'lamp reach in rows 10-20, cols 85-150: median {np.nanmedian(reach):.0f}, 10-90% {np.nanpercentile(reach, 10):.0f} {np.nanpercentile(reach, 90):.0f} DN; finite {np.isfinite(reach).mean():.2f}'
)
print('by column block, median reach and rate:')
for a in range(0, 300, 30):
    print(f'  cols {a}-{a + 30}: reach {np.nanmedian(mean_fit[2][10:21, a : a + 30]):.0f}')
for i, nm in enumerate('ab'):
    v = fits[:, i][(slice(None),) + sel]
    print(
        f'{nm}: median {np.nanmedian(v):.1f}, pixel sd {np.nanstd(v):.0f} DN at u=1; between epochs: '
        f'r {np.corrcoef(*[np.nan_to_num(x.ravel()) for x in v[[0, 2]]])[0, 1]:.2f}'
    )
dev = lambda f: (
    (f[0] * (4e4 / SC) ** 2 + f[1] * (4e4 / SC) ** 3) * SC / SC
)  # departure at 40 kDN in DN
dv = np.stack([dev(f[:2]) for f in fits])
dv0 = dv[0][sel].ravel()
dv2 = dv[2][sel].ravel()
g = np.isfinite(dv0) & np.isfinite(dv2)
print(
    f'departure of a pixel at 40 kDN: sd {np.nanstd(dv[0][sel]):.0f} DN ({1e2 * np.nanstd(dv[0][sel]) / 4e4:.2f}%); r between 2024 and 2026 {np.corrcoef(dv0[g], dv2[g])[0, 1]:+.2f}'
)
print('per column sum (rows 10-20) departure pattern about a 13-column median, %: sd', end=' ')
col = np.nanmean(dev(mean_fit[:2])[10:21], axis=0)
from scipy.ndimage import median_filter

sub = col[85:150]
print(f'{1e2 * np.std(sub - median_filter(sub, 13, mode="nearest")) / 4e4:.3f}')
np.savez(
    T + 'lamp_pixel_curves.npz', a=mean_fit[0], b=mean_fit[1], reach=mean_fit[2], rms=mean_fit[3]
)
