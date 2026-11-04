"""The residual per column of WASP-39 b repeats in odd and even blocks and partly in other visits. Is the
slope factor undercorrecting it, does it depend on the reads used, does it follow the column's flux
pattern, and can other visits predict it without SOSS? Uses wasp39_kappa.npz; also tries lower read
limits. Run from validation/.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / 'brainstorm'))
import prism_colsum_lc as C  # noqa: E402
import soss_fine as S  # noqa: E402

sys.argv = ['x']
OUT = Path('runs/prism_multi/brainstorm')
z = np.load(OUT / 'wasp39_kappa.npz')
T = ('wasp39', 'wasp6', 'wasp19a', 'hats72')
D = {t: {n: z[f'{t}_{n}'] for n in ('col', 'k', 'reads', 'wl', 'cols', 'flux')} for t in T}
d = D['wasp39']
wl, k, reads, cols = d['wl'], d['k'], d['reads'], d['cols']
fine = np.load(S.OUT)['fine']
use = np.nonzero((wl > 0.86) & (wl < 2.06) & np.isfinite(d['col'][:, 0]))[0]
tr = np.array(
    [
        S.truth_for_bins(np.array([wl[j] - 1e-3, wl[j] + 1e-3]), wl, np.eye(len(wl))[j], 2.0, fine)[
            0
        ]
        for j in use
    ]
)
W = wl[use]
cub = lambda y: y - np.polyval(np.polyfit(W, y, 3), W)
fm = d['flux'][use]
dep = np.median(tr[:, 0])


def summed(res, err):
    out = []
    for n in (1, 5):
        v, e = [], []
        for s in range(n):
            for i in range((len(res) - s) // n):
                j = np.arange(s + i * n, s + (i + 1) * n)
                w = fm[j] / fm[j].sum()
                v.append(np.sum(w * res[j]))
                e.append(np.sqrt(np.sum((w * err[j]) ** 2)))
        out.append(f'{n} col: {np.std(v):3.0f}/{np.median(e):3.0f}')
    return '  '.join(out)


err = 1e6 * np.hypot(d['col'][use, 1], tr[:, 1])
raw = cub(1e6 * (d['col'][use, 0] - tr[:, 0]))
res = cub(1e6 * (d['col'][use, 0] / k[use] - tr[:, 0]))
print('as now         ', summed(res, err))
print('(a) slope of the raw residual on (kappa - 1)*depth: 1 would mean kappa is exactly right')
x = cub(1e6 * dep * (k[use] - 1))
g = np.polyfit(x, raw, 1)[0]
print(f'  all: slope {g:.2f}; best-slope residual: {summed(raw - g * x, err)}')
for n in np.unique(reads[use]):
    m = reads[use] == n
    if m.sum() > 5:
        s = np.polyfit(x[m], raw[m], 1)[0]
        print(
            f'  {int(n)} reads ({m.sum()} columns): slope {s:.2f}, r {np.corrcoef(x[m], raw[m])[0, 1]:+.2f}, rms raw {raw[m].std():.0f}, after kappa {res[m].std():.0f}, after best slope {(raw[m] - s * x[m]).std():.0f}; noise {np.median(err[m]):.0f}'
        )
hp = lambda y: y - median_filter(y, 13, mode='nearest')
print('(b) what the residual follows, column pattern about a 13-column median')
lf = hp(np.log(d['flux']))[use]
pr = np.corrcoef(res, lf)[0, 1]
print(
    f'  ln flux: rms {1e2 * lf.std():.2f}%, r with residual {pr:+.2f}, with raw {np.corrcoef(raw, lf)[0, 1]:+.2f}, with kappa {np.corrcoef(x, lf)[0, 1]:+.2f}'
)
print('    reads per column; the same read counts in other visits?')
for t in T:
    i = np.searchsorted(D[t]['cols'], cols[use])
    print(
        f'    {t:8s} match with WASP-39 reads {np.mean(D[t]["reads"][i] == reads[use]):.2f}; median flux at peak {D[t]["flux"].max():.0f}; depth {1e6 * np.nanmedian(D[t]["col"][use, 0]):.0f}'
    )
print(
    '(c) predict the WASP-39 residual from other visits only (fractional, after kappa, about a 13-column median)'
)
preds = {}
for t in T[1:]:
    x_ = D[t]
    y = x_['col'][:, 0] / x_['k']
    y = np.nan_to_num(y, nan=np.nanmedian(y))
    preds[t] = (hp(y) / np.median(y))[use]
    fr = np.nanmedian(x_['col'][use, 1] / x_['col'][use, 0])
    print(
        f'  {t:8s} r with the residual {np.corrcoef(preds[t], res)[0, 1]:+.2f}; noise {1e2 * fr:.2f}%'
    )
for name, ts in (
    ('wasp6', ('wasp6',)),
    ('all three', T[1:]),
    ('wasp6+wasp19a', ('wasp6', 'wasp19a')),
):
    w = np.array([1 / np.nanmedian(D[t]['col'][use, 1] / D[t]['col'][use, 0]) ** 2 for t in ts])
    p = sum(a * preds[t] for a, t in zip(w, ts)) / w.sum()
    xp = cub(1e6 * dep * p)
    s = np.polyfit(xp, res, 1)[0]
    print(
        f'  from {name:14s} slope {s:.2f}; subtract with slope 1: {summed(res - xp, err)}; with best slope: {summed(res - s * xp, err)}'
    )
print('(d) lower read limits, per column')
wide = np.load(C.WIDE_LD)
ok = np.isfinite(wide['centres']) & np.isfinite(wide['q1'])
import json  # noqa: E402

for xmax in (53e3, 46e3, 40e3, 32e3):
    r = C.run('wasp39', None, directory='runs/prism_multi/means', quiet=True, xmax=xmax)
    orb = json.loads(str(r['orbit']))
    kk = r['resp_a'] / r['resp_b']
    a = np.array(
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
    rs = cub(1e6 * (a[:, 0] / kk[use] - tr[:, 0]))
    print(
        f'  xmax {xmax / 1e3:.0f} kDN: {summed(rs, 1e6 * np.hypot(a[:, 1], tr[:, 1]))}; median reads {np.median(r["reads"][use]):.0f}; r with the 53 kDN residual {np.corrcoef(rs, res)[0, 1]:+.2f}',
        flush=True,
    )
