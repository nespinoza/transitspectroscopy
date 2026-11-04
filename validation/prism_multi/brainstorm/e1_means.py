"""E1 with clipped-mean blocks: WASP-39 b against SOSS at the PRISM resolution, with and without the
per-column response factor, for the read limits. Run from validation/.
"""

import sys

import numpy as np

sys.path.insert(0, 'prism_multi')
sys.path.insert(0, 'prism_multi/brainstorm')
import prism_colsum_lc as C
import soss_fine as S

B = 'runs/prism_multi/brainstorm/'
RANGES = ((0.6, 2.06), (0.86, 2.06), (1.0, 1.7), (2.06, 2.8))
fine = np.load(S.OUT)['fine']


def stats(edges, depth, error, truth, label):
    wl = 0.5 * (edges[:-1] + edges[1:])
    out = []
    for lo, hi in RANGES:
        m = (wl > lo) & (wl < hi) & np.isfinite(depth) & np.isfinite(truth[:, 0])
        r = 1e6 * (depth[m] - truth[m, 0])
        c = r - np.polyval(np.polyfit(wl[m], r, 3), wl[m])
        e = 1e6 * np.hypot(error[m], truth[m, 1])
        out.append(
            f'{lo}-{hi}: mean {r.mean():5.0f} rms {r.std():4.0f} cubic {c.std():4.0f} '
            f'err {1e6 * np.median(error[m]):3.0f} exp {np.median(e):3.0f} chi2 '
            f'{np.sum(c**2 / e**2):4.0f}/{m.sum() - 4}'
        )
    print(f'{label:30s} ' + ' | '.join(out), flush=True)


def wide(edges, depth, error, truth, n=5):
    wl = 0.5 * (edges[:-1] + edges[1:])
    m = np.nonzero((wl > 0.86) & (wl < 2.06) & np.isfinite(depth) & np.isfinite(truth[:, 0]))[0]
    k = len(m) // n
    r, e = [], []
    for i in range(k):
        j = m[i * n : (i + 1) * n]
        r.append(1e6 * np.mean(depth[j] - truth[j, 0]))
        e.append(1e6 * np.sqrt(np.sum(error[j] ** 2 + truth[j, 1] ** 2)) / n)
    r = np.array(r)
    return f'0.2 um bins: rms {r.std():4.0f} about line {(r - np.polyval(np.polyfit(np.arange(k), r, 1), np.arange(k))).std():4.0f} expected {np.median(e):3.0f}'


for xmax in (53e3, 50e3, 46e3, 40e3):
    r = C.run(
        'wasp39',
        f'{B}e1m_lt{int(xmax / 1e3)}',
        xmax=xmax,
        directory='runs/prism_multi/means',
        quiet=True,
    )
    t = S.truth_for_bins(r['edges'], r['wl'], np.median(r['flux'], axis=0), 2.0, fine)
    stats(r['edges'], r['depth'], r['error'], t, f'< {xmax / 1e3:.0f} kDN, raw')
    print('    ', wide(r['edges'], r['depth'], r['error'], t))
    stats(
        r['edges'],
        r['depth'] / r['kappa'],
        r['error'] / r['kappa'],
        t,
        f'< {xmax / 1e3:.0f} kDN, /kappa',
    )
    print('    ', wide(r['edges'], r['depth'] / r['kappa'], r['error'] / r['kappa'], t))
r = C.run(
    'wasp39',
    f'{B}e1m_slopes',
    xmax=53e3,
    sigma_reset=1e6,
    directory='runs/prism_multi/means',
    quiet=True,
)
t = S.truth_for_bins(r['edges'], r['wl'], np.median(r['flux'], axis=0), 2.0, fine)
stats(r['edges'], r['depth'], r['error'], t, 'slopes only, < 53 kDN')
