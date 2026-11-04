"""E1 variants on the clipped-mean WASP-39 data: aperture, baseline order, curve, zero correction.
All against SOSS at the PRISM resolution, with the per-column response factor. Run from validation/."""

import sys

import numpy as np

sys.path.insert(0, 'prism_multi')
sys.path.insert(0, 'prism_multi/brainstorm')
import prism_colsum_lc as C
import soss_fine as S

fine = np.load(S.OUT)['fine']
RANGES = ((0.6, 2.06), (0.86, 2.06), (1.0, 1.7), (2.06, 2.8))


def stats(r, label):
    t = S.truth_for_bins(r['edges'], r['wl'], np.median(r['flux'], axis=0), 2.0, fine)
    wl = 0.5 * (r['edges'][:-1] + r['edges'][1:])
    d, err = r['depth'] / r['kappa'], r['error'] / r['kappa']
    txt = []
    for lo, hi in RANGES:
        m = (wl > lo) & (wl < hi) & np.isfinite(d) & np.isfinite(t[:, 0])
        rr = 1e6 * (d[m] - t[m, 0])
        c = rr - np.polyval(np.polyfit(wl[m], rr, 3), wl[m])
        e = 1e6 * np.hypot(err[m], t[m, 1])
        txt.append(
            f'{lo}-{hi}: mean {rr.mean():4.0f} cubic {c.std():4.0f} err '
                f'{1e6 * np.median(err[m]):3.0f} chi2 {np.sum(c**2 / e**2):3.0f}/{m.sum() - 4}'
        )
    m = np.nonzero((wl > 0.86) & (wl < 2.06) & np.isfinite(d) & np.isfinite(t[:, 0]))[0]
    b = [1e6 * np.mean((d - t[:, 0])[m[i * 5 : (i + 1) * 5]]) for i in range(len(m) // 5)]
    txt.append(f'0.2um rms {np.std(b):3.0f}')
    print(f'{label:34s} ' + ' | '.join(txt), flush=True)


D = 'runs/prism_multi/means'
for label, kw in (
    ('rows +-5, 53 kDN (reference)', dict()),
    ('rows +-4', dict(half_rows=4)),
    ('rows +-6', dict(half_rows=6)),
    ('rows +-7', dict(half_rows=7)),
    ('rows +-3', dict(half_rows=3)),
    ('quadratic baseline', dict(order=2)),
    ('no zero correction', dict(zero_correct=False)),
    ('curve 0024 mean', dict(curve='0024')),
    ('skip 2000 integrations', dict(skip=2000)),
):
    stats(C.run('wasp39', None, directory=D, quiet=True, **kw), label)
