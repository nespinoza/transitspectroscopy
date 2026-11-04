"""Does the per-column slope factor kappa inject the 100 ppm per column? kappa = A/B comes from each
column's own read increments, and depth = raw depth/kappa. Compares WASP-39 b against SOSS with no
factor, the per-column factor, and factors smoothed over columns (within runs of equal read count, so
real jumps at a read boundary stay). Also: the repeatable part of the pattern (odd against even blocks),
and whether the pattern of kappa and of the depth repeats between visits. Run from validation/.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / 'brainstorm'))
import prism_colsum_lc as C  # noqa: E402
import soss_fine as S  # noqa: E402

OUT = Path('runs/prism_multi/brainstorm')
wide = np.load(C.WIDE_LD)
ok = np.isfinite(wide['centres']) & np.isfinite(wide['q1'])


def raw_columns(r, per):
    """Per column: raw depth (no factor), its error, odd and even block depths."""
    orb = json.loads(str(r['orbit']))
    wl, flux, t = r['wl'], r['flux'].astype(float), r['times']
    out = np.full((len(wl), 4), np.nan)
    for j in np.nonzero((wl > 0.7) & (wl < 2.5))[0]:
        q1, q2 = (np.interp(wl[j], wide['centres'][ok], wide[n][ok]) for n in ('q1', 'q2'))
        d, e, _ = C.fit_bin(flux[:, j], t, orb, per, q1, q2, 1)
        out[j] = (
            d,
            e,
            C.fit_bin(flux[::2, j], t[::2], orb, per, q1, q2, 1)[0],
            C.fit_bin(flux[1::2, j], t[1::2], orb, per, q1, q2, 1)[0],
        )
    return out


def smooth_k(k, reads, size):
    """Median over `size` columns within each run of equal read count."""
    s = k.copy()
    edges = np.r_[0, np.nonzero(np.diff(reads))[0] + 1, len(k)]
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a >= 3:
            s[a:b] = median_filter(k[a:b], min(size, b - a), mode='nearest')
    return s


data = {}
for t, kw in (
    ('wasp39', dict(directory='runs/prism_multi/means')),
    ('wasp6', {}),
    ('wasp19a', {}),
    ('hats72', {}),
):
    r = C.run(t, None, quiet=True, **kw)
    per = C.ORBITS['wasp39']['per'] if t == 'wasp39' else C.PERIODS[t]
    data[t] = dict(
        col=raw_columns(r, per),
        k=r['resp_a'] / r['resp_b'],
        reads=r['reads'],
        wl=r['wl'],
        cols=r['cols'],
        flux=np.median(r['flux'], axis=0),
    )
    print(t, 'done', flush=True)
np.savez(OUT / 'wasp39_kappa.npz', **{f'{t}_{n}': v for t, d in data.items() for n, v in d.items()})
d = data['wasp39']
wl, k, reads = d['wl'], d['k'], d['reads']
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
fm = d['flux'][use]


def about_cubic(y):
    return y - np.polyval(np.polyfit(wl[use], y, 3), wl[use])


def scan(label, factor):
    res = about_cubic(1e6 * (d['col'][use, 0] / factor[use] - tr[:, 0]))
    err = 1e6 * np.hypot(d['col'][use, 1] / factor[use], tr[:, 1])
    out = []
    for n in (1, 4, 5, 12):
        v, e = [], []
        for start in range(n):
            for i in range((len(res) - start) // n):
                j = np.arange(start + i * n, start + (i + 1) * n)
                w = fm[j] / fm[j].sum()
                v.append(np.sum(w * res[j]))
                e.append(np.sqrt(np.sum((w * err[j]) ** 2)))
        out.append(f'{n}: {np.std(v):3.0f}/{np.median(e):3.0f}')
    print(f'  {label:28s} columns summed: scatter/expected  ' + '  '.join(out), flush=True)
    return res


print('WASP-39 b against SOSS, cubic removed')
print(
    f'  kappa at these columns: median {np.median(k[use]):.4f}, rms about a 9-column median {1e2 * np.std(k[use] - median_filter(k[use], 9, mode="nearest")):.2f}%, depth equivalent {1e6 * np.median(d["col"][use, 0]) * np.std(k[use] - median_filter(k[use], 9, mode="nearest")):.0f} ppm'
)
res = scan('per column (as now)', k)
scan('none', np.ones_like(k))
for size in (3, 5, 9, 15, 25):
    scan(f'smoothed over {size} columns', smooth_k(k, reads, size))
scan(
    'band mean per read count',
    np.array(
        [np.median(k[use][reads[use] == reads[j]]) if j in use else 1.0 for j in range(len(k))]
    ),
)
o = about_cubic(1e6 * (d['col'][use, 2] / k[use] - tr[:, 0]))
e = about_cubic(1e6 * (d['col'][use, 3] / k[use] - tr[:, 0]))
o0 = about_cubic(1e6 * (d['col'][use, 2] - tr[:, 0]))
e0 = about_cubic(1e6 * (d['col'][use, 3] - tr[:, 0]))
print(
    f'  odd against even blocks, residual per column: r {np.corrcoef(o, e)[0, 1]:+.2f} (with kappa), {np.corrcoef(o0, e0)[0, 1]:+.2f} (without); covariance gives a repeatable {np.sqrt(max(np.cov(o, e)[0, 1], 0)):.0f} ppm (note SOSS is shared)'
)
print(
    'between visits, columns 85-150, about a 13-column median: pattern of raw depth / r with WASP-39; pattern of kappa / r with WASP-39'
)
sel = (d['cols'] > 85) & (d['cols'] < 150)


def pat(y):
    return y - median_filter(np.nan_to_num(y, nan=np.nanmedian(y)), 13, mode='nearest')


d0, k0 = pat(d['col'][:, 0])[sel] / np.nanmedian(d['col'][sel, 0]), pat(d['k'])[sel]
for t, x in data.items():
    a = pat(x['col'][:, 0])[sel] / np.nanmedian(x['col'][sel, 0])
    b = pat(x['k'])[sel]
    c = pat(x['col'][:, 0] / x['k'])[sel] / np.nanmedian(x['col'][sel, 0])
    g = np.isfinite(a) & np.isfinite(d0)
    d1 = pat(d['col'][:, 0] / d['k'])[sel] / np.nanmedian(d['col'][sel, 0])
    print(
        f'  {t:8s} raw {1e2 * np.nanstd(a):.2f}% r {np.corrcoef(a[g], d0[g])[0, 1]:+.2f}; kappa {1e2 * np.std(b):.2f}% r {np.corrcoef(b, k0)[0, 1]:+.2f}; corrected {1e2 * np.nanstd(c):.2f}% r {np.corrcoef(c[g], d1[g])[0, 1]:+.2f}; noise {1e2 * np.nanmedian(x["col"][sel, 1] / x["col"][sel, 0]):.2f}%; centroid peak col {x["cols"][np.argmax(x["flux"])]}',
        flush=True,
    )
