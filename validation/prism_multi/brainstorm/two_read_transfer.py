"""Does the fine pattern of the two-read columns 89-121 transfer from WASP-6 to WASP-39 b, without SOSS?
Also lists which visits have two reads in those columns. Run from validation/."""

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))
import prism_colsum_lc as C  # noqa: E402
import soss_fine as S  # noqa: E402

z = np.load('runs/prism_multi/brainstorm/wasp39_kappa.npz')
wl, k, col, cols, reads = (z[f'wasp39_{n}'] for n in ('wl', 'k', 'col', 'cols', 'reads'))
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
W, cc = wl[use], cols[use]
cub = lambda y: y - np.polyval(np.polyfit(W, y, 3), W)
res = cub(1e6 * (col[use, 0] / k[use] - tr[:, 0]))
err = 1e6 * np.hypot(col[use, 1], tr[:, 1])
pat = lambda y, n: y - median_filter(np.nan_to_num(y, nan=np.nanmedian(y)), n, mode='nearest')
y6 = z['wasp6_col'][:, 0] / z['wasp6_k']
d6 = np.nanmedian(y6[use])
e6 = np.nanmedian(z['wasp6_col'][use, 1])
dep = np.median(tr[:, 0])
print(f'WASP-6 noise per column, scaled to WASP-39 depth: {1e6 * e6 * dep / d6:.0f} ppm')
for size in (9, 13, 21, 41):
    p = cub(1e6 * dep * pat(y6, size)[use] / d6)
    for lo, hi in ((89, 121), (121, 133), (133, 150)):
        m = (cc >= lo) & (cc < hi)
        s = np.polyfit(p[m], res[m], 1)[0]
        print(
            f'  median over {size:2d} columns, cols {lo}-{hi} ({m.sum()}): r {np.corrcoef(p[m], res[m])[0, 1]:+.2f}, slope {s:.2f}, '
            f'scatter {res[m].std():.0f} -> slope 1 {(res[m] - p[m]).std():.0f}, best slope {(res[m] - s * p[m]).std():.0f}; noise {np.median(err[m]):.0f}, with WASP-6 noise added {np.hypot(np.median(err[m]), 1e6 * e6 * dep / d6):.0f}'
        )
print(
    'visits with the same two-read columns (WASP-39 columns 89-121 below the 53 kDN limit at read 2, above at read 3):'
)
w39 = np.nonzero((cols >= 89) & (cols < 121))[0]
for t, pat_ in C.VISITS.items():
    try:
        ramps, _, first, rows, c_, _ = C.load_blocks(pat_)
    except Exception:
        continue
    med = np.median(ramps[:60], axis=0)
    del ramps
    pk = med[:, np.abs(rows - 15) <= 5].max(1)
    pk = np.maximum(np.maximum(pk, np.roll(pk, 1, 1)), np.roll(pk, -1, 1))
    n = (pk < 53e3).sum(0)
    idx = np.searchsorted(c_, cols[w39])
    print(
        f'  {t:12s} peak {med[:, np.abs(rows - 15) <= 5].max():6.0f} groups {med.shape[0]:2d}; fraction with two reads {np.mean(n[idx] == 2):.2f}; {dict(zip(*[x.tolist() for x in np.unique(n[idx], return_counts=True)]))}',
        flush=True,
    )
