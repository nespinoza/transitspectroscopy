"""Is the time-correlated noise in the blue bands stellar or instrumental? The same fake-transit test on
stars of different types in the same detector columns: out-of-transit stretches only, a fake transit of
fixed duration, the band light curve divided by the reference band (common changes cancel). The ratio of
the fake scatter to its formal white-noise error says how much slow noise each band has.
Run from validation/.
"""

import os
import sys
from pathlib import Path

import numpy as np

os.environ['PRISM_DATASETS'] = 'all'
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_colsum_lc as C  # noqa: E402
import prism_share_model as M  # noqa: E402

L = C.own_curve('lamp')
BANDS = {
    '0.76-1.0': (0.76, 1.0),
    '1.0-1.32': (1.0, 1.32),
    '1.32-1.64': (1.32, 1.64),
    '1.64-2.2': (1.64, 2.2),
    '3.0-4.2': (3.0, 4.2),
}
REF = (2.2, 3.0)
TARGETS = {
    'wasp39': 'G/K',
    'hats72': 'K',
    'wasp103': 'F',
    'kepler167': 'K',
    'toi3984': 'M4',
    'toi3714': 'M2',
    'lp791': 'M6',
    'teegarden': 'M7',
    'trappist1a': 'M8',
    'trappist1b': 'M8',
    'trappist1c': 'M8',
    'trappist1d': 'M8',
}
C.VISITS.update(kepler167='kepler167_04101', teegarden='teegarden_04101')
DUR = 0.04  # days, about the duration of TRAPPIST-1 e


def fake_depths(flux, times, wl, good, segs):
    """Fake depths and white-noise errors per band, for one visit."""
    ref = flux[:, good & (wl > REF[0]) & (wl < REF[1])].sum(1)
    res = {}
    for bn, (lo, hi) in BANDS.items():
        f = flux[:, good & (wl >= lo) & (wl < hi)].sum(1) / ref
        f = f / np.median(f)
        depths, errs = [], []
        for seg in segs:
            ts = times[seg]
            if len(seg) < 25 or ts[-1] - ts[0] < 2.5 * DUR:
                continue
            x = (ts - ts.mean()) / (ts.max() - ts.min())
            step = max(int(DUR / np.median(np.diff(ts)) / 4), 1)
            lo_i, hi_i = np.searchsorted(ts, [ts[0] + 0.8 * DUR, ts[-1] - 0.8 * DUR])
            for tc in ts[lo_i:hi_i:step]:
                box = np.exp(-0.5 * ((ts - tc) / (DUR / 2.355)) ** 4)
                terms = [np.ones_like(x), x] + ([x**2] if ts[-1] - ts[0] > 4 * DUR else [])
                A = np.c_[np.stack(terms, 1), -box]
                c, *_ = np.linalg.lstsq(A, f[seg], rcond=None)
                cov = np.linalg.inv(A.T @ A) * np.var(np.diff(f[seg])) / 2
                depths.append(c[-1])
                errs.append(np.sqrt(cov[-1, -1]))
        res[bn] = (np.array(depths), np.array(errs))
    return res


def report(res_list, label):
    out = []
    for bn in BANDS:
        d = np.concatenate([r[bn][0] for r in res_list])
        e = np.concatenate([r[bn][1] for r in res_list])
        if len(d) < 8:
            out.append(f'{bn}: too few')
            continue
        scat = 1.4826 * np.median(np.abs(d - np.median(d)))
        out.append(f'{bn}: {1e6 * scat:4.0f}/{1e6 * np.median(e):3.0f}={scat / np.median(e):4.1f}')
    n = sum(len(r[next(iter(BANDS))][0]) for r in res_list)
    print(f'{label:24s} n {n:4d} ' + ' | '.join(out), flush=True)


print('fake depth scatter / white-noise error (ppm), band relative to 2.2-3.0 um')
for t, kind in TARGETS.items():
    ramps, times, first, rows, cols, block = C.load_blocks(C.VISITS[t])
    pat, ranges = M.OOT[t]
    use = np.any([(first >= max(a, 1000)) & (first + block <= b) for a, b in ranges], axis=0)
    ramps, times, first = ramps[use], times[use], first[use]
    med = np.median(ramps[:, 0], axis=0)
    center = int(rows[np.argmax(np.median(med[:, (cols > 80) & (cols < 200)], axis=1))])
    flux, w, reads, var, _ = C.column_fluxes(ramps, rows, cols, center, 5, 53e3, 27.9, L)
    del ramps
    wl = C.wavelengths(cols)
    good = np.isfinite(wl) & np.isfinite(var) & (cols < 330)
    segs = np.split(np.arange(len(first)), np.nonzero(np.diff(first) > 3 * block)[0] + 1)
    report([fake_depths(flux, times, wl, good, segs)], f'{t} ({kind})')
import prism_trappist as T  # noqa: E402

pars, tm = T.load_shapes()
allv = T.load_visits()
print('TRAPPIST-1, stretches between transits, by program')
groups = {}
for ex, v in allv.items():
    keep = v['mask'].copy()
    for i in range(len(v['names'])):
        keep &= np.abs(v['t'] - tm[(ex, i)]) > 0.035
    idx = np.nonzero(keep)[0]
    segs = np.split(idx, np.nonzero(np.diff(idx) > 3)[0] + 1)
    r = fake_depths(v['flux'].astype(float), v['t'], v['wl'], v['good'], segs)
    groups.setdefault(ex[:5], []).append(r)
    groups.setdefault('all', []).append(r)
for k, rs in groups.items():
    report(rs, 'program ' + k)
