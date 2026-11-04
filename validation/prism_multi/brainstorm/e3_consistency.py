"""E3: consistency without truth. In each visit with a transit, the depth recorded by the
linearised column sum at read k against read 0, from the light curve of their ratio (so shared
noise cancels), per band, compared with what the local slope predicts (kappa_k - kappa_0). Reads
before the first fill. Run from validation/.
"""

import sys, json

import numpy as np

sys.path.insert(0, 'prism_multi')
import prism_colsum_lc as C

B = 'runs/prism_multi/brainstorm/'
L = C.own_curve('lamp')
EDGES = np.round(np.arange(0.70, 1.8001, 0.1), 2)
VISITS = (
    'wasp39',
    'trappist1a',
    'trappist1b',
    'trappist1c',
    'trappist1d',
    'wasp103',
    'hats72',
    'toi3714',
    'toi3984',
    'lp791',
    'wasp6',
    'wasp19a',
    'wasp19b',
    'toi4010',
    'kepler51',
)
SKIP = {'kepler51': 300}
rows_out = {}
print('visit: read k vs read 0, weighted over bins whose read k is before the first fill:')
print('  excess depth (data minus slope prediction) in percent of the depth, its error, bins')
for t in VISITS:
    ramps, times, first, rows, cols, block = C.load_blocks(C.VISITS[t])
    use = first >= SKIP.get(t, 1000)
    ramps, times = ramps[use], times[use]
    med = np.median(ramps[:, 0], axis=0)
    center = int(rows[np.argmax(np.median(med[:, (cols > 80) & (cols < 200)], axis=1))])
    rsel = np.abs(rows - center) <= 5
    keep_col = (cols > 40) & (cols < 200)
    wl = C.wavelengths(cols)
    full = np.median(ramps, axis=0)
    peak = full[:, rsel].max(1)
    peak = np.maximum(np.maximum(peak, np.roll(peak, 1, 1)), np.roll(peak, -1, 1))
    chunks = np.array_split(np.arange(len(ramps)), max(1, len(ramps) // 100))
    q = np.concatenate([L(ramps[ch])[:, :, rsel].sum(2) for ch in chunks])  # blocks, reads, cols
    del ramps
    K = q.shape[1]
    white = q[:, 0][:, keep_col].sum(1)
    orbit = dict(C.ORBITS.get(t, {}), per=C.PERIODS.get(t, 10.0))
    wide = np.load(C.WIDE_LD)
    orb = C.fit_white(white, times, orbit, 0.2, 0.3, 1)
    x = (times - times.mean()) / (times.max() - times.min())
    s0 = C.transit_model(times, orb['t0'], orb['rp'], orbit['per'], orb['a'], orb['inc'], 0.2, 0.3)
    s1 = C.transit_model(
        times, orb['t0'], orb['rp'] * 1.01, orbit['per'], orb['a'], orb['inc'], 0.2, 0.3
    )
    shape = (s0 - s1) / (orb['rp'] ** 2 * 0.0201)  # per unit of depth
    depth0 = orb['rp'] ** 2
    t_ = np.arange(1, K + 1.0)
    result = np.full((len(EDGES) - 1, K, 3), np.nan)
    for b, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        m = (wl >= lo) & (wl < hi)
        if not m.any():
            continue
        c = q[:, :, m].sum(2)
        cmed = np.median(c, axis=0)
        inc = np.diff(np.r_[0.0, cmed])
        r = inc.copy()
        ok_reads = [k for k in range(K) if peak[k, m].max() < 53e3]
        for k in ok_reads[1:]:
            # slope at reads 0 and k, from the increments (read 0 side: first interval is 1 + tau)
            s_k = 0.5 * (r[k] + r[k + 1]) if k + 1 in ok_reads else r[k] + 0.5 * (r[k] - r[k - 1])
            s_0 = r[1]
            kap_k, kap_0 = t_[k] * s_k / cmed[k], t_[0] * s_0 / cmed[0]
            ratio = (c[:, k] / cmed[k]) / (c[:, 0] / cmed[0])
            design = np.column_stack([np.ones_like(x), x, -shape])
            coef = np.linalg.lstsq(design, ratio, rcond=None)[0]
            e = ratio - design @ coef
            cov = np.linalg.inv(design.T @ design) * np.var(e)
            result[b, k] = (
                coef[2] - (kap_k - kap_0) * depth0,
                np.sqrt(cov[2, 2]) * C.beta_factor(e),
                kap_k - kap_0,
            )
    rows_out[t] = result
    txt = []
    for k in range(1, K):
        v = result[:, k]
        good = np.isfinite(v[:, 0])
        if good.sum() >= 1:
            w = 1 / v[good, 1] ** 2
            mean, err = np.sum(w * v[good, 0]) / w.sum(), 1 / np.sqrt(w.sum())
            chi2 = np.sum((v[good, 0] - mean) ** 2 * w)
            txt.append(
                f'r{k}: {100 * mean / depth0:+.2f} +- {100 * err / depth0:.2f} (chi2 '
                    f'{chi2:.0f}/{good.sum() - 1 if good.sum() > 1 else 1})'
            )
    print(
        f'{t:11s} depth {1e6 * depth0:6.0f} ppm, a/R* {orb["a"]:5.1f}: ' + ' '.join(txt), flush=True
    )
np.savez(B + 'e3_consistency.npz', edges=EDGES, **rows_out)
