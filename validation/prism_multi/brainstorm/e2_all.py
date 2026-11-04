"""E2 on every TRAPPIST-1 SUB512 visit reduced so far (column sums of prism_reduce_sums.py):
spectrum per visit, planet from the ephemeris, saturated band against its neighbours,
repeatability between visits of one planet. Also the slopes-only version, as a comparison. Run
from validation/.
"""

import sys, glob, json, re

import numpy as np

sys.path.insert(0, 'prism_multi')
import prism_colsum_lc as C

B = 'runs/prism_multi/brainstorm/'
EPHEM = {
    'b': (1.510826, 2457322.51736),
    'c': (2.421937, 2457282.80728),
    'd': (4.049219, 2457670.14165),
    'e': (6.101013, 2457660.37859),
    'f': (9.207540, 2457671.39767),
    'g': (12.352446, 2457665.34937),
    'h': (18.772866, 2457662.55284),
}
EDGES = np.round(np.arange(0.68, 4.3201, 0.16), 2)
SATBAND = (1.0, 1.32)
wide = None


def load(exposure):
    fs = sorted(glob.glob(f'runs/prism_multi/sums/sums_trappist1_{exposure}-seg*.npz'))
    a = [np.load(f) for f in fs]
    sums = np.concatenate([x['sums'] for x in a])
    t = np.concatenate([x['mid_time'] for x in a])
    first = np.concatenate([x['first_int'] for x in a])
    return sums, t, first, a[0]['med'], a[0]['rows'], a[0]['cols'], int(a[0]['center'])


def planets_in(t0, t1):
    out = []
    for name, (per, t_ref) in EPHEM.items():
        n = np.round((0.5 * (t0 + t1) + 2400000.5 - t_ref) / per)
        # time stamps in the files are BJD - 2400000.5 as stored by the reduction
        tc = t_ref + n * per - 2400000.5
        out.append((name, tc, per))
    return out


exposures = sorted(
    {
        re.sub(r'-seg.*', '', f.split('sums_trappist1_')[1])
        for f in glob.glob('runs/prism_multi/sums/*.npz')
    }
)
results = {}
wl_all = None
for ex in exposures:
    # complete exposures only: segments are contiguous from integration 0
    sums, t, first, med, rows, cols, center = load(ex)
    use = first >= 500
    sums, t = sums[use], t[use]
    K = sums.shape[1]
    wl = C.wavelengths(cols)
    rsel = np.abs(rows - center) <= 5
    peak = med[:, rsel].max(1)
    pk = np.maximum(np.maximum(peak, np.roll(peak, 1, 1)), np.roll(peak, -1, 1))
    allowed = pk < 53e3
    s_corr = C.remove_zero_drift(sums, med[-1, rsel].max(0), cols)
    mean_sum = np.median(s_corr, axis=0)
    w, var = C.read_weights(mean_sum, allowed, int(rsel.sum()), 27.9)
    flux = (s_corr * w[None]).sum(1)
    reads = allowed.sum(0)
    a, b, tau = C.response_factor(mean_sum, w, reads)
    ws, _ = C.read_weights(np.median(sums, axis=0), allowed, int(rsel.sum()), 3e3)
    flux_s = (sums * ws[None]).sum(1)
    good = np.isfinite(wl) & np.isfinite(var) & (cols < 330)
    white = flux[:, good & (wl > 0.8) & (wl < 3.5)].sum(1)
    # planet: the deepest smooth dip, then the ephemeris
    q1, q2 = 0.15, 0.3
    orbit = dict(per=10.0)
    o = C.fit_white(white, t, orbit, q1, q2, 1)
    tc = o['t0']
    near = [
        (abs(((tc + 2400000.5 - tr + per / 2) % per) - per / 2) * 24, nm)
        for nm, (per, tr) in EPHEM.items()
    ]
    near.sort()
    planet = near[0][1] if near[0][0] < 1.5 else '?'
    x = (t - t.mean()) / (t.max() - t.min())
    deps, errs, deps_s = [], [], []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = good & (wl >= lo) & (wl < hi)
        if not m.any():
            deps.append(np.nan), errs.append(np.nan), deps_s.append(np.nan)
            continue
        d, e, _ = C.fit_bin(flux[:, m].sum(1), t, o, 10.0, q1, q2, 1)
        kap = a[m].sum() / b[m].sum()
        ds, _, _ = C.fit_bin(flux_s[:, m].sum(1), t, o, 10.0, q1, q2, 1)
        deps.append(d / kap), errs.append(e), deps_s.append(ds)
    results[ex] = dict(
        planet=planet,
        offset_hours=near[0][0],
        depth=np.array(deps),
        err=np.array(errs),
        depth_slopes=np.array(deps_s),
        rp2=o['rp'] ** 2,
        ngroups=K,
        a=o['a'],
        nblocks=len(t),
        reads_core=float(np.median(reads[(wl > 1.05) & (wl < 1.3)])),
        runs=2,
    )
    print(
        f"{ex}: planet {planet} ({near[0][0]:.2f} h), K {K}, {len(t)} blocks, depth {1e6 * o['rp'] ** 2:.0f}, a/R*(10 d) {o['a']:.0f}, "
        f"reads core {results[ex]['reads_core']:.0f}, median err {1e6 * np.nanmedian(errs):.0f}",
        flush=True,
    )
c = 0.5 * (EDGES[:-1] + EDGES[1:])
sat = (c > SATBAND[0]) & (c < SATBAND[1])
adj = ((c > 0.76) & (c < 1.0)) | ((c > 1.32) & (c < 1.64))
print('saturated band minus its neighbours, per visit (ppm), estimator and slopes only:')
per_planet = {}
for ex, r in results.items():
    wd = 1 / r['err'] ** 2
    v = (np.nansum(r['depth'][sat] * wd[sat]) / np.nansum(wd[sat])) - (
        np.nansum(r['depth'][adj] * wd[adj]) / np.nansum(wd[adj])
    )
    vs = (np.nansum(r['depth_slopes'][sat] * wd[sat]) / np.nansum(wd[sat])) - (
        np.nansum(r['depth_slopes'][adj] * wd[adj]) / np.nansum(wd[adj])
    )
    e = np.sqrt(1 / np.nansum(wd[sat]) + 1 / np.nansum(wd[adj]))
    print(
        f'   {ex} {r["planet"]}: {1e6 * v:+6.0f} +- {1e6 * e:3.0f} | {1e6 * vs:+6.0f}', flush=True
    )
    per_planet.setdefault(r['planet'], []).append(r)
print('repeatability per planet: spectrum minus its own white level, visit to visit, bins 0.16 um')
for pl, rs in sorted(per_planet.items()):
    if len(rs) < 2:
        print(f'  {pl}: one visit')
        continue
    d = np.array([r['depth'] for r in rs])
    e = np.array([r['err'] for r in rs])
    d = d - np.nanmean(d, axis=1, keepdims=True)
    mean = np.nansum(d / e**2, axis=0) / np.nansum(1 / e**2, axis=0)
    chi = ((d - mean) / e) ** 2
    print(
        f'  {pl}: {len(rs)} visits; chi2/dof all bins '
            f'{np.nansum(chi) / (np.isfinite(chi).sum() - np.isfinite(mean).sum()):.2f}; '
        f'saturated band '
            f'{np.nansum(chi[:, sat]) / max(np.isfinite(chi[:, sat]).sum() - sat.sum(), 1):.2f}; '
        f'combined error in the band '
            f'{1e6 * np.nanmedian(1 / np.sqrt(np.nansum(1 / e[:, sat] ** 2, axis=0))):.0f} '
                f'ppm per bin',
        flush=True,
    )
np.savez(
    B + 'e2_all.npz',
    edges=EDGES,
    exposures=json.dumps(list(results)),
    **{k + '_depth': v['depth'] for k, v in results.items()},
    **{k + '_err': v['err'] for k, v in results.items()},
    **{k + '_slopes': v['depth_slopes'] for k, v in results.items()},
    planets=json.dumps({k: v['planet'] for k, v in results.items()}),
)
