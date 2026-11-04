"""What is the unexplained scatter of WASP-39 b against SOSS? (1) Scatter against the number of columns
summed: exchange between neighbouring columns cancels quickly when they are summed. (2) Does the pattern
per column repeat in other bright visits? That would point to fixed pixels, and needs no SOSS. (3) What
the residual follows: reads used, charge at the last read, the local slope factor, the charge curvature
along the row (horizontal sharing), and CRDS's per-pixel deviation in the core pixel.
Run from validation/.
"""

import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / 'brainstorm'))
import prism_colsum_lc as C  # noqa: E402
import soss_fine as S  # noqa: E402

OUT = Path('runs/prism_multi/brainstorm')
wide = np.load(C.WIDE_LD)
ok = np.isfinite(wide['centres']) & np.isfinite(wide['q1'])


def per_column(r, per):
    orb = json.loads(str(r['orbit']))
    wl, flux, t = r['wl'], r['flux'].astype(float), r['times']
    half = len(t) // 2
    out = np.full((len(wl), 4), np.nan)
    for j in np.nonzero((wl > 0.7) & (wl < 2.5))[0]:
        q1, q2 = (np.interp(wl[j], wide['centres'][ok], wide[n][ok]) for n in ('q1', 'q2'))
        d, e, _ = C.fit_bin(flux[:, j], t, orb, per, q1, q2, 1)
        k = r['resp_a'][j] / r['resp_b'][j]
        odd = C.fit_bin(flux[::2, j], t[::2], orb, per, q1, q2, 1)[0]
        even = C.fit_bin(flux[1::2, j], t[1::2], orb, per, q1, q2, 1)[0]
        out[j] = d / k, e, odd / k, even / k
    return out


r = C.run('wasp39', None, directory='runs/prism_multi/means', quiet=True)
col = per_column(r, C.ORBITS['wasp39']['per'])
wl, cols = r['wl'], r['cols']
fine = np.load(S.OUT)['fine']
use = np.nonzero((wl > 0.86) & (wl < 2.06) & np.isfinite(col[:, 0]))[0]
tr = np.array(
    [
        S.truth_for_bins(np.array([wl[j] - 1e-3, wl[j] + 1e-3]), wl, np.eye(len(wl))[j], 2.0, fine)[
            0
        ]
        for j in use
    ]
)
res = 1e6 * (col[use, 0] - tr[:, 0])
w_ = wl[use]
res -= np.polyval(np.polyfit(w_, res, 3), w_)
err = 1e6 * np.hypot(col[use, 1], tr[:, 1])
noise_oe = 1e6 * (col[use, 2] - col[use, 3]) / 2
print(
    f'per column: {len(use)} columns, scatter {res.std():.0f}, formal {np.median(err):.0f}, odd-even noise {noise_oe.std():.0f}'
)
print('(1) scatter against columns summed (flux-weighted), SOSS at PRISM resolution, cubic removed')
print(
    '    columns: scatter, expected from errors, excess; lag-1 autocorrelation per column '
    f'{np.corrcoef(res[1:], res[:-1])[0, 1]:+.2f}, lag-2 {np.corrcoef(res[2:], res[:-2])[0, 1]:+.2f}'
)
fm = np.median(r['flux'], axis=0)[use]
for n in (1, 2, 3, 4, 6, 8, 12):
    m = len(res) // n
    v, e = [], []
    for start in range(n):  # every phase of the grouping, for stability
        k = (len(res) - start) // n
        for i in range(k):
            j = np.arange(start + i * n, start + (i + 1) * n)
            w = fm[j] / fm[j].sum()
            v.append(np.sum(w * res[j]))
            e.append(np.sqrt(np.sum((w * err[j]) ** 2)))
    v, e = np.array(v), np.array(e)
    print(
        f'    {n:2d}: {v.std():4.0f}, {np.median(e):3.0f}, excess {np.sqrt(max(v.var() - np.median(e) ** 2, 0.0)):4.0f}',
        flush=True,
    )
# (3) what it follows
ramps, _, first, rows, c_all, _ = C.load_blocks(C.VISITS['wasp39'], 'runs/prism_multi/means')
med = np.median(ramps[first >= 1000], axis=0)
del ramps
rsel = np.abs(rows - 15) <= 5
reads = r['reads'][use]
last = np.array([med[max(int(r['reads'][j]) - 1, 0), rsel, j].max() for j in use])
kap = (r['resp_a'] / r['resp_b'])[use]
top_row = np.array([np.argmax(med[1, :, j]) for j in use])
core = np.array([med[max(int(r['reads'][j]) - 1, 0), top_row[i], j] for i, j in enumerate(use)])
core_m = np.array(
    [med[max(int(r['reads'][j]) - 1, 0), top_row[i], j - 1] for i, j in enumerate(use)]
)
core_p = np.array(
    [med[max(int(r['reads'][j]) - 1, 0), top_row[i], j + 1] for i, j in enumerate(use)]
)
lap = core_m + core_p - 2 * core
lin = fits.getdata(C.CRDS / 'jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)
dev = []
for i, j in enumerate(use):
    px_r, px_c = 64 + rows[top_row[i]], 1024 + cols[j]
    x = core[i]
    c_ = lin[:, px_r, px_c]
    c_med = np.median(
        lin[:, px_r - 2 : px_r + 3, px_c - 8 : px_c + 9].reshape(lin.shape[0], -1), axis=1
    )
    q = sum(c_[k] * x**k for k in range(1, len(c_))) / c_[1]
    qm = sum(c_med[k] * x**k for k in range(1, len(c_med))) / c_med[1]
    dev.append(q / qm - 1)
dev = np.array(dev)
rng = np.random.default_rng(2)
print('(3) correlation of the column residual with possible causes (permutation p)')
for name, x in (
    ('reads used', reads),
    ('charge at the last read', last),
    ('slope factor', kap),
    ('charge curvature along the row', lap),
    ('|curvature|', np.abs(lap)),
    ('CRDS 0024 core pixel deviation', dev),
    ('wavelength gradient of flux', np.gradient(np.log(fm))),
):
    rc = np.corrcoef(res, x)[0, 1]
    p = np.mean(
        np.abs([np.corrcoef(rng.permutation(res), x)[0, 1] for _ in range(4000)]) >= abs(rc)
    )
    print(f'    {name:32s} r {rc:+.2f} (p {p:.3f})', flush=True)
print(
    f'    residual by reads: '
    + '; '.join(
        f'{int(k)}: rms {res[reads == k].std():.0f} (n {(reads == k).sum()})'
        for k in np.unique(reads)
        if (reads == k).sum() > 3
    )
)
# (2) other bright visits, truth-free: residual about a running median over columns
base = {}


def about_smooth(y):
    s = median_filter(np.nan_to_num(y, nan=np.nanmedian(y)), 13, mode='nearest')
    return 1e6 * (y - s)


base['wasp39'] = about_smooth(col[:, 0])
others = {
    'wasp6': 'wasp6',
    'wasp19a': 'wasp19a',
    'toi4010': 'toi4010',
    'toi4010b': 'toi4010b',
    'hats72': 'hats72',
    'trappist': None,
}
for t in ('wasp6', 'wasp19a', 'hats72'):
    try:
        rr = C.run(t, None, quiet=True)
    except Exception as ex:
        print(t, 'failed', ex)
        continue
    cc = per_column(rr, C.PERIODS[t])
    base[t] = about_smooth(cc[:, 0])
    print(
        t,
        'white depth',
        round(1e6 * json.loads(str(rr['orbit']))['rp'] ** 2),
        'center',
        int(rr['center']),
        flush=True,
    )
sel = (cols > 85) & (cols < 150)
print(
    '(2) column pattern (about a running median) between visits, columns 85-150: rms, and correlation with WASP-39, in fractions of each depth'
)
d0 = base['wasp39'][sel]
for t, y in base.items():
    y_ = y[sel]
    g = np.isfinite(y_) & np.isfinite(d0)
    print(
        f'    {t:9s} rms {np.nanstd(y_):4.0f} ppm; r with WASP-39 {np.corrcoef(y_[g], d0[g])[0, 1]:+.2f}',
        flush=True,
    )
np.savez(
    OUT / 'wasp39_excess.npz',
    res=res,
    cols=cols[use],
    wl=w_,
    err=err,
    **{f'pat_{k}': v for k, v in base.items()},
)
