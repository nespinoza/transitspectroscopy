"""Lamp ramps: own non-linearity in uniform light (interior of the slit image) against the CRDS
files and against the slope measured on the stellar cores; the slit edge as a clean sharing
experiment.""" 
import sys, glob, urllib.request, os
import numpy as np
from astropy.io import fits

LAMP = 'runs/prism_multi/brainstorm/lamp'
CRDS = os.path.expanduser('~/crds_cache/references/jwst/nirspec')
meds = {}
for label, fs in (
    ('2024', 'jw06647001001_01202_00001'),
    ('2025', 'jw09275001001_01202_00001'),
    ('2026', 'jw12554001001_01202_00001'),
):
    p = f'{LAMP}/{fs}.fits'
    if not os.path.exists(p):
        q = f'{LAMP}/lamp_9275.fits' if label == '2025' else None
        if q and os.path.exists(q):
            os.rename(q, p)
        else:
            urllib.request.urlretrieve(
                'https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/'
                f'{fs}_nrs1_uncal.fits',
                p,
            )
    c = fits.getdata(p, 'SCI').astype(np.float32)
    meds[label] = np.median(c, axis=0)
    print(label, c.shape, flush=True)
m = meds['2025']
K, nr, nc = m.shape
rate = (m[10] - m[0]) / 10
rows_in = np.arange(9, 21)
lit = np.zeros((nr, nc), bool)
good_col = np.median(rate[9:21], axis=0) > 300
lit[np.ix_(rows_in, np.nonzero(good_col)[0])] = True
# uniformity: exclude pixels different from their 4 neighbours by more than 8 %
nbmean = (
    np.roll(rate, 1, 0) + np.roll(rate, -1, 0) + np.roll(rate, 1, 1) + np.roll(rate, -1, 1)
) / 4
lit &= np.abs(rate / np.maximum(nbmean, 1) - 1) < 0.08
print(
    'uniform lit pixels',
    lit.sum(),
    'columns',
    np.nonzero(good_col)[0][[0, -1]],
    'rate median',
    np.median(rate[lit]),
    'max counts',
    np.percentile((m[-1] - m[0])[lit], [50, 99]),
)
# CRDS curves
l24 = fits.getdata(f'{CRDS}/jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)[
    :, 64 : 64 + 32, 1024 : 1024 + 512
]
l22 = fits.getdata(f'{CRDS}/jwst_nirspec_linearity_0022.fits', 'COEFFS').astype(float)[
    :, 958 : 958 + 32, 1024 : 1024 + 512
]
sb = None
for f in sorted(glob.glob(f'{CRDS}/jwst_nirspec_superbias_*.fits')):
    h = fits.getheader(f)
    if h.get('DETECTOR') == 'NRS1' and 'SUB512' in str(h.get('SUBARRAY', '')):
        sb = fits.getdata(f, 'SCI').astype(float)
        print('superbias', os.path.basename(f), sb.shape)
        break


def dln(lin, x):
    """-d ln(increment)/dx of the recorded counts implied by a linearity file (increment ~
    1/q'(x))."""
    n = lin.shape[0]
    q1 = sum(k * lin[k] * x ** (k - 1) for k in range(1, n))
    q2 = sum(k * (k - 1) * lin[k] * x ** (k - 2) for k in range(2, n))
    return -q2 / q1


edges = np.arange(0, 48e3, 4e3)
for label, m in meds.items():
    r = (m[10] - m[0]) / 10
    X = m - m[0] + r  # counts above the reset (one group before group 0)
    D = np.diff(m, axis=0)
    # slope of ln(D) vs X per pixel in charge bins, using 10-group smoothing
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sl = []
        for i, j in np.argwhere(lit):
            x = X[1:, i, j]
            k = (x >= lo) & (x < hi)
            if k.sum() < 8:
                continue
            p = np.polyfit(x[k], D[k, i, j], 1)
            sl.append(p[0] / np.polyval(p, 0.5 * (lo + hi)))
        out.append(
            (
                0.5 * (lo + hi),
                np.median(sl) if len(sl) > 5 else np.nan,
                1.4826 * np.median(np.abs(np.array(sl) - np.median(sl))) / np.sqrt(max(len(sl), 1))
                if len(sl) > 5
                else np.nan,
                len(sl),
            )
        )
    print(
        f'-- lamp {label}: d ln(increment)/dX per kDN, interior of the slit image (uniform light)'
    )
    for mid, s, e, n in out:
        pix = np.argwhere(lit)
        c24 = np.median([dln(l24[:, i, j], mid) for i, j in pix[:300]]) * 1e3
        c22 = np.median([dln(l22[:, i, j], mid) for i, j in pix[:300]]) * 1e3
        print(
            f'   X {mid / 1e3:5.1f} kDN: {s * 1e3:8.4f} +- {e * 1e3:6.4f} (n {n:4d}); CRDS '
                f'0024 {c24:8.4f}; CRDS 0022 {c22:8.4f}'
        )
# recorded vs linear at the end of the ramp, median over uniform pixels
m = meds['2025']
r = np.median(np.diff(m[:21], axis=0), axis=0)
X = m - m[0] + r
tt = np.arange(K) + 1
lin_end = r * tt[-1]
print(
    'recorded/linear (linear from the first 20 increments) at X=10,20,30,40 kDN; per pixel median'
)
for q in (5e3, 10e3, 20e3, 30e3, 40e3, 45e3):
    v = []
    for i, j in np.argwhere(lit)[::3]:
        k = np.searchsorted(X[:, i, j], q)
        if 0 < k < K:
            v.append(X[k, i, j] / (r[i, j] * tt[k]))
    print(f'   {q / 1e3:5.0f} kDN: {np.median(v):.4f} (n {len(v)})')


# per-pixel repeatability between epochs: deviation of d ln D/dX above 20 kDN and below
def slopes(m, lo, hi):
    r = (m[10] - m[0]) / 10
    X = m - m[0] + r
    D = np.diff(m, axis=0)
    out = np.full(lit.sum(), np.nan)
    for a, (i, j) in enumerate(np.argwhere(lit)):
        x = X[1:, i, j]
        k = (x >= lo) & (x < hi)
        if k.sum() >= 10:
            p = np.polyfit(x[k], D[k, i, j], 1)
            out[a] = p[0] / np.polyval(p, 0.5 * (lo + hi))
    return out


for lo, hi in ((3e3, 20e3), (20e3, 42e3)):
    s = {k: slopes(meds[k], lo, hi) for k in meds}
    ok = np.all([np.isfinite(s[k]) for k in s], axis=0)
    cols = np.argwhere(lit)[:, 1]
    dev = {k: s[k][ok] - np.median(s[k][ok]) for k in s}
    a = np.corrcoef(dev['2024'], dev['2025'])[0, 1]
    b = np.corrcoef(dev['2025'], dev['2026'])[0, 1]
    pix = np.argwhere(lit)[ok]
    c24 = np.array([dln(l24[:, i, j], 0.5 * (lo + hi)) for i, j in pix])
    c22 = np.array([dln(l22[:, i, j], 0.5 * (lo + hi)) for i, j in pix])
    print(
        f'per-pixel slope deviation {lo / 1e3:.0f}-{hi / 1e3:.0f} kDN: n {ok.sum()}, sd '
            f'{dev["2025"].std() * 1e3:.4f}/kDN; epoch r 2024-25 {a:.2f}, 2025-26 {b:.2f}; '
                f'with CRDS 0024 {np.corrcoef(dev["2025"], c24 - np.median(c24))[0, 1]:.2f}, '
                    f'0022 {np.corrcoef(dev["2025"], c22 - np.median(c22))[0, 1]:.2f}'
    )
# slit edge: rows 7,8 and 21,22,23 relative to the interior: growth of the increment with counts
print(
    'slit edge, columns with interior rate > 300: last 20 increments / first 20 increments '
        'per row; interior counts at end'
)
cols = np.nonzero(good_col)[0]
m = meds['2025']
d = np.diff(m, axis=0)
for i in range(3, 27):
    a = np.median(d[:20, i][:, cols], axis=0)
    b = np.median(d[-20:, i][:, cols], axis=0)
    print(
        f'   row {i:2d}: first {np.median(a):8.1f} DN/group, last {np.median(b):8.1f}, ratio '
            f'{np.median(b / np.maximum(a, 1)):7.3f}, counts end '
                f'{np.median((m[-1] - m[0])[i, cols]):8.0f}'
    )
np.savez('runs/prism_multi/brainstorm/lamp_meds.npz', **meds, lit=lit)
