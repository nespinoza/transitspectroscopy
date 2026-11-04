"""E1 of cloude_brainstorming.md: WASP-39 b full light curves from linearised column sums against
SOSS and against the pipeline group cut, for a scan of settings. Run from validation/.
  python prism_multi/brainstorm/e1_wasp39.py
"""

import sys

import numpy as np

sys.path.insert(0, 'prism_multi')
import prism_colsum_lc as C

OUT = 'runs/prism_multi/brainstorm/e1'
R = 'wasp39/results/'
SOSS = {o: np.load(R + f'soss_spectrum_self_ld_order{o}.npz') for o in (1, 2)}
TRUTH = {
    round(float(e), 2): (float(d), float(er))
    for o in (2, 1)
    for e, d, er in zip(SOSS[o]['edges'][:-1], SOSS[o]['depth'], SOSS[o]['error'])
}
RANGES = ((0.6, 2.06), (0.86, 2.06), (1.0, 1.7), (2.06, 2.84))


def table(edges, depth, error):
    t = [
        (float(a), float(b), float(c), *TRUTH[round(float(a), 2)])
        for a, b, c in zip(edges[:-1], depth, error)
        if round(float(a), 2) in TRUTH and np.isfinite(b)
    ]
    return np.array(t)


def stats(t, label):
    wl = t[:, 0] + 0.02
    out = []
    for lo, hi in RANGES:
        m = (wl > lo) & (wl < hi)
        if m.sum() < 5:
            continue
        r = 1e6 * (t[m, 1] - t[m, 3])
        c = r - np.polyval(np.polyfit(wl[m], r, 3), wl[m])
        ep, es = 1e6 * np.median(t[m, 2]), 1e6 * np.median(t[m, 4])
        chi2 = np.sum(c**2 / (1e12 * (t[m, 2] ** 2 + t[m, 4] ** 2)))
        out.append(
            f'{lo}-{hi}: mean {r.mean():5.0f} rms {r.std():4.0f} cubic {c.std():4.0f} err '
            f'{ep:3.0f} (SOSS {es:3.0f}) chi2 {chi2:5.0f}/{m.sum() - 4}'
        )
    print(f'{label:44s} ' + ' | '.join(out), flush=True)


def wide_bins(t, factor=5):
    """Same comparison in wider bins, errors combined (saturated range)."""
    wl = t[:, 0] + 0.02
    m = (wl > 0.86) & (wl < 2.06)
    d = t[m]
    n = len(d) // factor
    r = [
        (d[i * factor : (i + 1) * factor, 1] - d[i * factor : (i + 1) * factor, 3]).mean()
        for i in range(n)
    ]
    e = [
        np.sqrt(
            np.sum(
                d[i * factor : (i + 1) * factor, 2] ** 2 + d[i * factor : (i + 1) * factor, 4] ** 2
            )
        )
        / factor
        for i in range(n)
    ]
    r, e = 1e6 * np.array(r), 1e6 * np.array(e)
    return f'0.2 um bins: rms {r.std():4.0f} expected {np.median(e):3.0f}'


pipe = np.load(R + 'prism_spectrum_trunccrds_best_ld.npz')
tp = table(pipe['edges'], pipe['depth'], pipe['error'])
stats(tp, 'pipeline cut (slopes, full light curves)')
print('   ', wide_bins(tp))
for label, kw in (
    ('lamp, reset, < 53 kDN', dict()),
    ('lamp, reset, < 50 kDN', dict(xmax=50e3)),
    ('lamp, reset, < 46 kDN', dict(xmax=46e3)),
    ('lamp, reset, < 40 kDN', dict(xmax=40e3)),
    ('lamp, slopes only, < 53 kDN', dict(sigma_reset=1e6)),
    ('0024 mean, reset, < 53 kDN', dict(curve='0024')),
    ('0024 mean, reset, < 50 kDN', dict(curve='0024', xmax=50e3)),
    ('lamp, reset, < 53 kDN, rows +-4', dict(half_rows=4)),
    ('lamp, reset, < 53 kDN, rows +-3', dict(half_rows=3)),
    ('lamp, reset, < 53 kDN, rows +-7', dict(half_rows=7)),
    ('lamp, reset, < 53 kDN, quadratic baseline', dict(order=2)),
):
    name = (
        OUT + '_' + label.replace(', ', '_').replace(' ', '').replace('<', 'lt').replace('+-', 'pm')
    )
    res = C.run('wasp39', name, quiet=True, **kw)
    t = table(res['edges'], res['depth'], res['error'])
    stats(t, label)
    print('   ', wide_bins(t), '; orbit', res['orbit'][:70], flush=True)
