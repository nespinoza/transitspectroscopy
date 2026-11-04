"""Follow-up of flat4_pixel_test.py. Only pixels whose FLAT4 second read stays below the knee (30-46 kDN)
are corrected. Does the lamp predict the star's slope factor in those columns, with what slope, and does
the residual against SOSS fall? Also: is the knee pattern in columns 121-180 a fill-level pattern, how
the residual depends on the SOSS line width assumed, and where the pattern repeats in WASP-6.
Run from validation/.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))
import prism_colsum_lc as C  # noqa: E402
import soss_fine as S  # noqa: E402

T = Path('runs/prism_multi/brainstorm')
f4 = np.load(T / 'flat4_pixels.npz')
e = np.load(T / 'lamp_own_curve.npy')
SC = 6e4
L0 = lambda x: (x / SC + sum(c * (x / SC) ** (n + 2) for n, c in enumerate(e))) * SC
a = np.where((f4['x2'] > 30e3) & (f4['x2'] < 46e3), f4['a'], 0.0)
print(
    f'pixels corrected {(a != 0).sum()}; by column block: '
    + ', '.join(
        f'{lo}-{lo + 10}: {(a[10:21, lo : lo + 10] != 0).sum()}' for lo in range(95, 135, 10)
    )
)
wide = np.load(C.WIDE_LD)
ok = np.isfinite(wide['centres']) & np.isfinite(wide['q1'])
fine = np.load(S.OUT)['fine']
_, _, _, rows, cols, _ = C.load_blocks(C.VISITS['wasp39'], 'runs/prism_multi/means')
A = a[np.ix_(rows, cols)]
orig = C.own_curve
runs = {}
for label, use_a in (('shared', False), ('clean', True)):
    if use_a:
        C.own_curve = lambda *_, **__: (
            lambda x: L0(np.asarray(x, float)) + SC * A * (np.asarray(x, float) / SC) ** 2
        )
    r = C.run('wasp39', None, directory='runs/prism_multi/means', quiet=True)
    C.own_curve = orig
    orb = json.loads(str(r['orbit']))
    wl, reads, kk = r['wl'], r['reads'], r['resp_a'] / r['resp_b']
    use = np.nonzero((wl > 0.86) & (wl < 2.06) & np.isfinite(r['flux'][0]))[0]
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
    runs[label] = dict(
        d=dd, k=kk[use], wl=wl[use], cols=r['cols'][use], reads=reads[use], all_wl=wl, use=use
    )
s, c = runs['shared'], runs['clean']
W, cc = s['wl'], s['cols']
truth = lambda fwhm: np.array(
    [
        S.truth_for_bins(
            np.array([s['all_wl'][j] - 1e-3, s['all_wl'][j] + 1e-3]),
            s['all_wl'],
            np.eye(len(s['all_wl']))[j],
            fwhm,
            fine,
        )[0]
        for j in s['use']
    ]
)
tr = truth(2.0)
cub = lambda y: y - np.polyval(np.polyfit(W, y, 3), W)
RANGES = {'89-105': (89, 105), '105-121': (105, 121), '121-133': (121, 133), '133-150': (133, 150)}
hp = lambda y: y - median_filter(y, 9, mode='nearest')
for nm, x in runs.items():
    raw = cub(1e6 * (x['d'][:, 0] - tr[:, 0]))
    res = cub(1e6 * (x['d'][:, 0] / x['k'] - tr[:, 0]))
    err = 1e6 * np.hypot(x['d'][:, 1], tr[:, 1])
    print(
        f'{nm}: all columns raw {raw.std():.0f}, with factor {res.std():.0f}, noise {np.median(err):.0f}'
    )
    for k_, (lo, hi) in RANGES.items():
        m = (cc >= lo) & (cc < hi)
        print(
            f'   cols {k_} ({m.sum():2d}): raw {raw[m].std():3.0f}, with factor {res[m].std():3.0f}, noise {np.median(err[m]):3.0f}, factor pattern {1e2 * hp(x["k"])[m].std():.2f}%'
        )
    x['raw'], x['res'] = raw, res
m = (cc >= 105) & (cc < 121)
dk = hp(s['k'])[m] - hp(c['k'])[m]  # what the lamp took out of the star's factor
dr = (c['raw'] - s['raw'])[m]
print(
    f'columns 105-121: fine pattern of the star factor against the part the lamp removes: r {np.corrcoef(hp(s["k"])[m], dk)[0, 1]:+.2f}, slope {np.polyfit(dk, hp(s["k"])[m], 1)[0]:.2f}'
)
print(
    f'  change in raw depth (lamp) against the change expected from the factor: r {np.corrcoef(dr, -1e6 * np.median(tr[:, 0]) * dk)[0, 1]:+.2f}, rms {dr.std():.0f} ppm'
)
print(
    f'  residual with factor: shared {s["res"][m].std():.0f}, clean {c["res"][m].std():.0f}; change against minus residual r {np.corrcoef((c["res"] - s["res"])[m], -s["res"][m])[0, 1]:+.2f}'
)
print('SOSS line width assumed (pixels FWHM), with factor, all columns, 1 column / columns 89-121:')
for fw in (1.0, 1.5, 2.0, 3.0, 4.0):
    t_ = truth(fw)
    y = cub(1e6 * (s['d'][:, 0] / s['k'] - t_[:, 0]))
    print(
        f'   {fw:.1f}: {y.std():.0f} / {y[(cc >= 89) & (cc < 121)].std():.0f}; SOSS error {1e6 * np.median(t_[:, 1]):.0f}'
    )
print('knee columns: per-pixel pattern against the pixel second read, FLAT4 stack')
x2, eps = f4['x2'], f4['eps']
for lo, hi in ((105, 121), (121, 150), (150, 180)):
    a_, b_ = x2[10:21, lo:hi].ravel(), eps[10:21, lo:hi].ravel()
    g = b_ != 0
    print(
        f'   cols {lo}-{hi}: x2 sd {a_[g].std():.0f} DN, pattern sd {1e2 * b_[g].std():.2f}%, r with x2 {np.corrcoef(a_[g], b_[g])[0, 1]:+.2f}, 5-95% of pattern {1e2 * np.percentile(b_[g], 5):+.2f} {1e2 * np.percentile(b_[g], 95):+.2f}%'
    )
z = np.load(T / 'wasp39_kappa.npz')
pat = lambda y: y - median_filter(np.nan_to_num(y, nan=np.nanmedian(y)), 13, mode='nearest')
i = np.searchsorted(z['wasp39_cols'], cc)
print('pattern after the factor against WASP-6, about a 13-column median, by column range:')
p39 = pat(z['wasp39_col'][:, 0] / z['wasp39_k'])[i]
p6 = pat(z['wasp6_col'][:, 0] / z['wasp6_k'])[i]
for k_, (lo, hi) in RANGES.items():
    m = (cc >= lo) & (cc < hi)
    print(f'   cols {k_}: r {np.corrcoef(p39[m], p6[m])[0, 1]:+.2f} (n {m.sum()})')
