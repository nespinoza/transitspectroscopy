"""Is the scatter between TRAPPIST-1 transits stellar or from the detector? Bands: the saturated band, its
neighbours and control bands; per transit, the band minus a control, as a fraction of the depth.
Tests: (1) scatter against noise, by band; (2) transits of two planets in one visit, against transits
paired at random; (3) correlation with the out-of-transit colour of the star in that visit (spots and
faculae change both); (4) correlation with the trace position, the detector alternative; (5) read limit.
Run from validation/ after prism_trappist.py.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_trappist as T  # noqa: E402

OUT = T.OUT
d = np.load(OUT / 'spectra.npz')
meta = json.loads(str(d['meta']))
dep, err, edges = d['dep'], d['err'], d['edges']
c = 0.5 * (edges[:-1] + edges[1:])
BANDS = {
    'sat 1.0-1.32': (1.0, 1.32),
    'nbr 0.76-1.0': (0.76, 1.0),
    'nbr 1.32-1.64': (1.32, 1.64),
    'ctrl 1.64-2.2': (1.64, 2.2),
    'ctrl 2.2-3.0': (2.2, 3.0),
    'ctrl 3.0-4.2': (3.0, 4.2),
}
REF = 'ctrl 2.2-3.0'
keep = np.array([m['planet'] != '?' and m['rms'] < T.MAX_RMS for m in meta])


def band(i, lo, hi):
    k = (c > lo) & (c < hi) & np.isfinite(dep[i]) & np.isfinite(err[i])
    w = 1 / err[i, k] ** 2
    return np.sum(w * dep[i, k]) / w.sum(), 1 / np.sqrt(w.sum())


vals = {b: np.array([band(i, *r) for i in range(len(meta))]) for b, r in BANDS.items()}
white = np.array([band(i, 0.8, 3.5)[0] for i in range(len(meta))])
print(
    'scatter between transits of (band - reference)/white depth, percent; and in ppm at the '
        'depth of e'
)
for pl in ('b', 'e'):
    idx = np.nonzero([keep[i] and meta[i]['planet'] == pl for i in range(len(meta))])[0]
    print(f' planet {pl}: {len(idx)} transits, white {1e6 * white[idx].mean():.0f} ppm')
    for b in BANDS:
        if b == REF:
            continue
        x = vals[b][idx, 0] - vals[REF][idx, 0]
        e = np.hypot(vals[b][idx, 1], vals[REF][idx, 1])
        exc = np.sqrt(max(x.var(ddof=1) - np.median(e) ** 2, 0.0))
        chi2 = np.sum(((x - np.sum(x / e**2) / np.sum(1 / e**2)) / e) ** 2)
        print(
            f'   {b:15s} mean {1e6 * x.mean():+6.0f} rms {1e6 * x.std(ddof=1):5.0f} noise '
                f'{1e6 * np.median(e):4.0f} excess {1e6 * exc:4.0f} chi2 {chi2:5.1f}/{len(x) - 1}'
        )
# (2) same visit
pairs = {}
for i, m in enumerate(meta):
    if keep[i]:
        pairs.setdefault(m['ex'], {}).setdefault(m['planet'], i)
pb = [(v['b'], v['e']) for v in pairs.values() if 'b' in v and 'e' in v]
print(f'same-visit pairs of b and e: {len(pb)}')
rng = np.random.default_rng(1)
for b in BANDS:
    if b == REF:
        continue
    x = np.array([(vals[b][i, 0] - vals[REF][i, 0]) / white[i] for i, _ in pb])
    y = np.array([(vals[b][j, 0] - vals[REF][j, 0]) / white[j] for _, j in pb])
    r = np.corrcoef(x, y)[0, 1]
    perm = np.array([np.corrcoef(x, rng.permutation(y))[0, 1] for _ in range(20000)])
    print(
        f'   {b:15s} r {r:+.2f}, p(random pairing at least as large) '
            f'{np.mean(perm >= r):.4f}; rms fractional b {100 * x.std():.2f}%, e '
                f'{100 * y.std():.2f}%'
    )
# (3) colour of the star out of transit, (4) trace position
visits = T.load_visits()
pars, times = T.load_shapes()
colour = {}
for ex, v in visits.items():
    tc = v['t']
    out = v['mask'].copy()
    sh = T.visit_shapes(v, pars, times) if len(v['names']) else np.zeros((len(tc), 0))
    if sh.shape[1]:
        out &= sh.sum(1) < 1e-4
    colour[ex] = {
        b: np.median(v['flux'][out][:, v['good'] & (v['wl'] > r[0]) & (v['wl'] < r[1])].sum(1))
        for b, r in BANDS.items()
    }
exs = list(colour)
ref_col = {b: np.median([colour[e][b] / colour[e][REF] for e in exs]) for b in BANDS}
idx = np.nonzero(keep)[0]
tt = np.array([meta[i]['tc'] for i in idx])
print(
    'per transit (all planets): (band - reference)/white depth against the out-of-transit '
        'colour ln(band/reference) and the trace position'
)
for b in BANDS:
    if b == REF:
        continue
    y = np.array([(vals[b][i, 0] - vals[REF][i, 0]) / white[i] for i in idx])
    col = np.array(
        [np.log(colour[meta[i]['ex']][b] / colour[meta[i]['ex']][REF] / ref_col[b]) for i in idx]
    )
    cen = np.array([meta[i]['centroid'] for i in idx])
    r_c = np.corrcoef(y, col)[0, 1]
    r_t = np.corrcoef(y, cen)[0, 1]
    pc = np.mean(
        np.abs([np.corrcoef(y, rng.permutation(col))[0, 1] for _ in range(5000)]) >= abs(r_c)
    )
    pt = np.mean(
        np.abs([np.corrcoef(y, rng.permutation(cen))[0, 1] for _ in range(5000)]) >= abs(r_t)
    )
    s = np.polyfit(col, y, 1)[0]
    print(
        f'   {b:15s} colour rms {100 * col.std():.2f}%: r {r_c:+.2f} (p {pc:.4f}), slope '
            f'{s:+.2f}; trace (rms {cen.std():.3f} row): r {r_t:+.2f} (p {pt:.4f}); rms y '
                f'{100 * y.std():.2f}%, after colour '
                    f'{100 * (y - np.polyval(np.polyfit(col, y, 1), col)).std():.2f}%',
        flush=True,
    )
np.savez(OUT / 'star_test.npz', **{b.replace(' ', '_'): vals[b] for b in BANDS})
