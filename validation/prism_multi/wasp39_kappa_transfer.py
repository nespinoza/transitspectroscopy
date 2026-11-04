"""Can a fainter visit, whose same columns have more reads below the limit, supply the fine column
pattern of the slope factor for WASP-39 b's two-read columns? Plus the summary figure. Uses
wasp39_kappa.npz. Run from validation/.
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / 'brainstorm'))
import soss_fine as S  # noqa: E402

z = np.load('runs/prism_multi/brainstorm/wasp39_kappa.npz')
get = lambda t, n: z[f'{t}_{n}']
wl, k, reads, col, flux = (get('wasp39', n) for n in ('wl', 'k', 'reads', 'col', 'flux'))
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
W = wl[use]
cub = lambda y: y - np.polyval(np.polyfit(W, y, 3), W)
err = 1e6 * np.hypot(col[use, 1], tr[:, 1])
base = cub(1e6 * (col[use, 0] / k[use] - tr[:, 0]))
two = reads[use] == 2
print(
    f'as now: all {base.std():.0f}; two-read columns {base[two].std():.0f}; noise {np.median(err):.0f}'
)
hp = lambda y: y - median_filter(y, 9, mode='nearest')
for t in ('wasp19a', 'wasp6', 'hats72'):
    kt, rt = get(t, 'k'), get(t, 'reads')
    print(
        f'  {t:8s} reads of WASP-39 two-read columns: '
        + str({int(n): int(((rt[use] == n) & two).sum()) for n in np.unique(rt[use][two])})
    )
    more = two & (rt[use] >= 3)
    new = k.copy()
    new[use[more]] = (k - hp(k) + hp(kt))[use[more]]
    r = cub(1e6 * (col[use, 0] / new[use] - tr[:, 0]))
    if more.sum() > 3:
        print(
            f'    those {more.sum()} columns: rms {base[more].std():.0f} -> {r[more].std():.0f}; kappa fine pattern r {np.corrcoef(hp(k)[use[more]], hp(kt)[use[more]])[0, 1]:+.2f}, rms here {1e2 * hp(k)[use[more]].std():.2f}%, there {1e2 * hp(kt)[use[more]].std():.2f}%'
        )
BLUE, ORANGE, INK2, GRID, SURFACE = '#2a78d6', '#d9711c', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update(
    {
        'figure.facecolor': SURFACE,
        'axes.facecolor': SURFACE,
        'savefig.facecolor': SURFACE,
        'font.size': 12,
        'axes.edgecolor': INK2,
        'xtick.color': INK2,
        'ytick.color': INK2,
        'axes.grid': True,
        'grid.color': GRID,
        'axes.axisbelow': True,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'legend.frameon': False,
        'axes.titlesize': 13,
        'axes.titlelocation': 'left',
    }
)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw=dict(width_ratios=[1.7, 1]))
a1.errorbar(W[two], base[two], err[two], ls='none', marker='o', ms=6, color=ORANGE, label='2 reads')
a1.errorbar(
    W[~two], base[~two], err[~two], ls='none', marker='s', ms=6, color=BLUE, label='3 to 5 reads'
)
a1.axhline(0, color=INK2, lw=1)
a1.set_xlabel('wavelength (micron)')
a1.set_ylabel('PRISM minus SOSS (ppm), cubic removed')
a1.set_title('WASP-39 b per column')
a1.legend(loc='upper right', ncol=2)
n = np.array([1, 2, 3, 4, 6, 8, 12])
fm = flux[use]
v, e = [], []
for m in n:
    vv, ee = [], []
    for s in range(m):
        for i in range((len(base) - s) // m):
            j = np.arange(s + i * m, s + (i + 1) * m)
            w = fm[j] / fm[j].sum()
            vv.append(np.sum(w * base[j]))
            ee.append(np.sqrt(np.sum((w * err[j]) ** 2)))
    v.append(np.std(vv))
    e.append(np.median(ee))
a2.loglog(n, v, marker='o', color=BLUE, lw=2, label='measured')
a2.loglog(n, e, marker='s', color=ORANGE, lw=2, label='expected from errors')
a2.set_xticks(n, [str(x) for x in n])
a2.minorticks_off()
a2.set_yticks([20, 50, 100], ['20', '50', '100'])
a2.set_xlabel('columns summed')
a2.set_ylabel('scatter (ppm)')
a2.set_title('Falls as if independent per column')
a2.legend()
fig.tight_layout()
fig.savefig('prism_multi/doc/brainstorm/fig_w39_columns.png', dpi=130)
