"""Per-pixel response from the fast FLAT4 lamp exposures (two reads, about 24 kDN per group at most,
six epochs). In a pixel whose curve departs from the shared one, the first read against the increment
departs from its neighbours; a second power per pixel is solved to remove that, relative to a local
median, so only the fine pattern enters. Pixels whose second read is below 25 kDN are left alone. Then
WASP-39 b is rerun: the raw scatter, the slope factor and the residual against SOSS, by column range.
Run from validation/. Output: runs/prism_multi/brainstorm/flat4_pixels.npz
"""

import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))
import prism_colsum_lc as C  # noqa: E402
import soss_fine as S  # noqa: E402
from prism_reduce_ramps import references  # noqa: E402

T = Path('runs/prism_multi/brainstorm')
LAMP = T / 'lamp'
EX = (
    'jw01123001001_02109_00001',
    'jw01486001001_01202_00001',
    'jw04458001001_02102_00001',
    'jw06647001001_01203_00001',
    'jw09275001001_01203_00001',
    'jw12554001001_01203_00001',
)
e = np.load(T / 'lamp_own_curve.npy')
SC = 6e4
L0 = lambda x: (x / SC + sum(c * (x / SC) ** (n + 2) for n, c in enumerate(e))) * SC
DARK = np.r_[0:4, 28:32]
XMIN = 25e3


def epoch(name):
    """x1, x2 per pixel with bias and dark-row level removed."""
    p = LAMP / f'{name}.fits'
    h = fits.getheader(p)
    bias = fits.getdata(references(h)['superbias'], 'SCI').astype(np.float32)
    if bias.shape != (h['SUBSIZE2'], h['SUBSIZE1']):
        r0, c0 = h['SUBSTRT2'] - 1, h['SUBSTRT1'] - 1
        bias = bias[r0 : r0 + h['SUBSIZE2'], c0 : c0 + h['SUBSIZE1']]
    c = fits.getdata(p, 'SCI', do_not_scale_image_data=True).astype(np.float32)
    bz = fits.getheader(p, 'SCI').get('BZERO', 0)
    m = np.median(c + bz, axis=0) - bias
    del c
    return m - np.median(m[:, DARK], axis=1, keepdims=True)


def solve_a(m):
    """Second-power coefficient per pixel from the fine pattern of R = L(x1)/(L(x2) - L(x1))."""
    x1, x2 = m
    L1, D = L0(x1), L0(x2) - L0(x1)
    with np.errstate(all='ignore'):
        R = L1 / D
    lit = x2 > XMIN
    Rf = np.where(lit, R, np.nan)
    Rm = np.where(np.isfinite(Rf), Rf, np.nanmedian(Rf))
    local = median_filter(Rm, size=(5, 15), mode='nearest')
    eps = np.where(lit, R - local, 0.0)
    u1, u2 = x1 / SC, x2 / SC
    with np.errstate(all='ignore'):
        dR = SC * u1**2 / D - L1 * SC * (u2**2 - u1**2) / D**2  # dR/da at a = 0
        a = np.where(lit, -eps / dR, 0.0)
    return np.nan_to_num(a), np.nan_to_num(eps), x2


ms = [epoch(n) for n in EX]
res = [solve_a(m) for m in ms]
print('fine pattern of first read over increment, per pixel, rows 10-20:')
for lo, hi in ((105, 121), (121, 150), (150, 180)):
    s = (np.arange(10, 21)[:, None], np.arange(lo, hi)[None])
    v = np.array([r[1][s].ravel() for r in res])
    x2 = np.median([r[2][s] for r in res])
    g = np.all(v != 0, axis=0)
    cc = np.corrcoef(v[:, g])
    early, late = v[:3].mean(0)[g], v[3:].mean(0)[g]
    print(
        f'  cols {lo}-{hi}: second read {x2:.0f} DN, lit {g.mean():.2f}, sd {1e2 * np.median(v[:, g].std(1)):.2f}%, r between epochs {np.median(cc[np.triu_indices(6, 1)]):+.2f}, '
        f'2022-23 v 2024-26 r {np.corrcoef(early, late)[0, 1]:+.2f}'
    )
stack = np.mean(ms, axis=0)
a, eps, x2 = solve_a(stack)
mad = 1.4826 * np.median(np.abs(a[a != 0]))
a[np.abs(a) > 6 * mad] = 0.0
print(
    f'a per pixel: MAD {mad:.2e}; effect at 50 kDN of a 1 MAD pixel {1e2 * SC * mad * (5e4 / SC) ** 2 / 5e4:.2f}%; pixels used {(a != 0).sum()}'
)
a_e = solve_a(np.mean(ms[:3], axis=0))[0]
a_l = solve_a(np.mean(ms[3:], axis=0))[0]
np.savez(T / 'flat4_pixels.npz', a=a, eps=eps, x2=x2, a_early=a_e, a_late=a_l)
wide = np.load(C.WIDE_LD)
ok = np.isfinite(wide['centres']) & np.isfinite(wide['q1'])
fine = np.load(S.OUT)['fine']
_, _, _, rows, cols, _ = C.load_blocks(C.VISITS['wasp39'], 'runs/prism_multi/means')
orig = C.own_curve
RANGES = ((89, 105), (105, 121), (121, 150), (150, 170))
out = {}
for label, map_ in (
    ('shared curve', None),
    ('FLAT4 all epochs', a),
    ('FLAT4 2022-23', a_e),
    ('FLAT4 2024-26', a_l),
):
    if map_ is not None:
        A = map_[np.ix_(rows, cols)]
        C.own_curve = lambda *_, A=A, **__: (
            lambda x: L0(np.asarray(x, float)) + SC * A * (np.asarray(x, float) / SC) ** 2
        )
    r = C.run('wasp39', None, directory='runs/prism_multi/means', quiet=True)
    C.own_curve = orig
    orb = json.loads(str(r['orbit']))
    wl, reads, kk = r['wl'], r['reads'], r['resp_a'] / r['resp_b']
    use = np.nonzero((wl > 0.86) & (wl < 2.06) & np.isfinite(r['flux'][0]))[0]
    tr = np.array(
        [
            S.truth_for_bins(
                np.array([wl[j] - 1e-3, wl[j] + 1e-3]), wl, np.eye(len(wl))[j], 2.0, fine
            )[0]
            for j in use
        ]
    )
    dd = np.array(
        [
            C.fit_bin(
                r['flux'][:, j].astype(float),
                r['times'],
                orb,
                C.ORBITS['wasp39']['per'],
                np.interp(wl[j], wide['centres'][ok], wide['q1'][ok]),
                np.interp(wl[j], wide['centres'][ok], wide['q2'][ok]),
                1,
            )[:2]
            for j in use
        ]
    )
    W = wl[use]
    cub = lambda y: y - np.polyval(np.polyfit(W, y, 3), W)
    raw = cub(1e6 * (dd[:, 0] - tr[:, 0]))
    res_ = cub(1e6 * (dd[:, 0] / kk[use] - tr[:, 0]))
    err = 1e6 * np.hypot(dd[:, 1], tr[:, 1])
    kh = kk[use] - median_filter(kk[use], 9, mode='nearest')
    fm = np.median(r['flux'], axis=0)[use]
    five = [
        np.sum(fm[i : i + 5] * res_[i : i + 5]) / fm[i : i + 5].sum() for i in range(len(res_) - 4)
    ]
    print(
        f'{label}: raw {raw.std():.0f}, with factor {res_.std():.0f}, noise {np.median(err):.0f}, 5 columns {np.std(five):.0f}, factor pattern {1e2 * kh.std():.2f}%'
    )
    c_ = r['cols'][use]
    for lo, hi in RANGES:
        m = (c_ >= lo) & (c_ < hi)
        print(
            f'   cols {lo}-{hi} ({m.sum():2d}, reads {int(np.median(reads[use][m]))}): raw {raw[m].std():3.0f}, with factor {res_[m].std():3.0f}, noise {np.median(err[m]):3.0f}, factor pattern {1e2 * kh[m].std():.2f}%',
            flush=True,
        )
    out[label] = (raw, res_, kh, c_)
base = out['shared curve']
for label in list(out)[1:]:
    print(
        f'{label} against shared: r of factor patterns {np.corrcoef(base[2], out[label][2])[0, 1]:+.2f}, r of residuals {np.corrcoef(base[1], out[label][1])[0, 1]:+.2f}'
    )
d_e, d_l = out['FLAT4 2022-23'][0] - base[0], out['FLAT4 2024-26'][0] - base[0]
print(
    f'change in raw depth from the early and the late map: r {np.corrcoef(d_e, d_l)[0, 1]:+.2f}, rms {d_e.std():.0f}, {d_l.std():.0f}'
)
for lo, hi in RANGES:
    m = (base[3] >= lo) & (base[3] < hi)
    p = out['FLAT4 all epochs'][0] - base[0]
    print(
        f'   cols {lo}-{hi}: predicted change rms {p[m].std():.0f}; r with minus(raw residual) {np.corrcoef(p[m], -base[0][m])[0, 1]:+.2f}, with minus(factor residual) {np.corrcoef(p[m], -base[1][m])[0, 1]:+.2f}'
    )
