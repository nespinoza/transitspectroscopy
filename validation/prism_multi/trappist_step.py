"""Is the step just past 1.32 um in TRAPPIST-1 b and e the star or the detector? (1) The same spectra from
reads below 30 kDN only. (2) Does it stay at one wavelength or one column? Transits are split into visits
whose spectrum sits several columns away and the others; a feature fixed in wavelength stays, one fixed in
column moves. Run from validation/.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_trappist as T  # noqa: E402

OUT = T.OUT
visits = {k: v for k, v in T.load_visits().items() if v['rms'] < T.MAX_RMS and len(v['names'])}
pars, times = T.load_shapes()
ld = np.load(OUT / 'ld.npy')
shifts = json.load(open(OUT / 'shifts.json'))
edges = np.round(np.arange(1.04, 1.7201, 0.04), 2)
c = 0.5 * (edges[:-1] + edges[1:])
REF = (1.6, 2.2)


def spectrum(v, flux_ra_rb):
    flux, ra, rb = flux_ra_rb
    out = {}
    u = dict(v)
    u['flux'], u['ra'], u['rb'] = flux, ra, rb
    dep = np.full((len(c), len(v['names'])), np.nan)
    err = dep.copy()
    for b, (lo, hi, ce) in enumerate(zip(edges[:-1], edges[1:], c)):
        f, kap = T.band_flux(u, lo, hi)
        if f is None:
            continue
        q = (float(np.interp(ce, ld[:, 0], ld[:, 1])), float(np.interp(ce, ld[:, 0], ld[:, 2])))
        cf, r, A = T.solve(f, v['t'], T.visit_shapes(v, pars, times, q), v['mask'])
        m = v['mask']
        cov = np.linalg.pinv(A[m].T @ A[m]) * np.var(r[m])
        dep[b] = cf[T.ORDER + 1 :] / kap
        err[b] = np.sqrt(np.diag(cov))[T.ORDER + 1 :]
    fr, kr = T.band_flux(u, *REF)
    cr, _, _ = T.solve(fr, v['t'], T.visit_shapes(v, pars, times), v['mask'])
    return dep - (cr[T.ORDER + 1 :] / kr)[None], err


rows = []
for ex, v in visits.items():
    low = T.visit_flux(ex, xmax=30e3)
    a, ea = spectrum(v, (v['flux'], v['ra'], v['rb']))
    b, eb = spectrum(v, (low['flux'], low['ra'], low['rb']))
    for i, n in enumerate(v['names']):
        if n in ('b', 'e'):
            rows.append(
                dict(pl=n, ex=ex, a=a[:, i], b=b[:, i], ea=ea[:, i], eb=eb[:, i], sh=shifts[ex])
            )


def stack(rs, key, ekey):
    d = np.array([r[key] for r in rs])
    e = np.array([r[ekey] for r in rs])
    w = np.where(np.isfinite(d), 1 / e**2, 0.0)
    return (np.nan_to_num(d) * w).sum(0) / w.sum(0), 1 / np.sqrt(w.sum(0))


print('wavelength: ' + ' '.join(f'{x:5.2f}' for x in c))
for pl in ('b', 'e'):
    rs = [r for r in rows if r['pl'] == pl]
    m1, e1 = stack(rs, 'a', 'ea')
    m2, e2 = stack(rs, 'b', 'eb')
    print(f'{pl}, {len(rs)} transits, relative to 1.6-2.2 um')
    print('  reads < 53 kDN: ' + ' '.join(f'{1e6 * x:5.0f}' for x in m1))
    print('  reads < 30 kDN: ' + ' '.join(f'{1e6 * x:5.0f}' for x in m2))
    print('  errors (white): ' + ' '.join(f'{1e6 * x:5.0f}' for x in e2))
    near = [r for r in rs if abs(r['sh']) < 0.5]
    far = [r for r in rs if r['sh'] < -0.9]
    if near and far:
        n1, _ = stack(near, 'a', 'ea')
        f1, fe = stack(far, 'a', 'ea')
        print(f'  shift |s| < 0.5 ({len(near)}): ' + ' '.join(f'{1e6 * x:5.0f}' for x in n1))
        print(
            f'  shift < -0.9   ({len(far)}): '
            + ' '.join(f'{1e6 * x:5.0f}' for x in f1)
            + f'  (error about {1e6 * np.median(fe):.0f})',
            flush=True,
        )
