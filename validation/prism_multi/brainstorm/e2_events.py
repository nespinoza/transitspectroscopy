"""E2 on all TRAPPIST-1 SUB512 visits: visits can hold several transits. Per visit: events found
one at a time in the white light (with flares masked), fitted jointly (time, depth, duration
shape) over a polynomial baseline; then per wavelength bin, one depth per event, linear in the
event shapes. Per event: planet, spectrum. Per planet: repeatability, and the saturated band
against its neighbours, with and without the reset as zero point. Run from validation/.
"""

import sys, glob, json, re

import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import median_filter

sys.path.insert(0, 'prism_multi')
import prism_colsum_lc as C

B = 'runs/prism_multi/brainstorm/'
EDGES = np.round(np.arange(0.68, 4.3201, 0.16), 2)
Q1, Q2, PER = 0.15, 0.3, 10.0
ORDER = 2
# a/P (per day), from Agol et al. 2021 a/R* and P, and approximate depth, to name the planet
PLANETS = {
    'b': (13.8, 7300, 1.510826),
    'c': (11.8, 6900, 2.421937),
    'd': (9.9, 3700, 4.049219),
    'e': (8.64, 4900, 6.101013),
    'f': (7.52, 6300, 9.207540),
    'g': (6.82, 7600, 12.352446),
    'h': (5.95, 3400, 18.772866),
}


def load(ex):
    fs = sorted(glob.glob(f'runs/prism_multi/sums/sums_trappist1_{ex}-seg*.npz'))
    a = [np.load(f) for f in fs]
    return (
        np.concatenate([x['sums'] for x in a]),
        np.concatenate([x['mid_time'] for x in a]),
        np.concatenate([x['first_int'] for x in a]),
        a[0]['med'],
        a[0]['rows'],
        a[0]['cols'],
        int(a[0]['center']),
    )


def shape(t, t0, a, b):
    a = max(abs(a), 1.5)
    inc = np.degrees(np.arccos(min(abs(b), 0.98 * a) / a))
    return (1 - C.transit_model(t, t0, 0.07, PER, a, inc, Q1, Q2)) / 0.07**2


def design(t, events):
    x = (t - t.mean()) / (t.max() - t.min())
    base = np.stack([x**k for k in range(ORDER + 1)], 1)
    return base, np.stack([shape(t, *e) for e in events], 1) if events else np.zeros((len(t), 0))


def solve(f, t, events, mask):
    base, sh = design(t, events)
    A = np.c_[base, -sh * np.median(f)]
    coef = np.linalg.lstsq(A[mask], f[mask], rcond=None)[0]
    return coef, f - A @ coef, A


def find_events(white, t):
    mask = np.ones(len(t), bool)
    events = []
    f = white / np.median(white)
    s = 1.4826 * np.median(np.abs(np.diff(f))) / np.sqrt(2)  # white noise per block
    for it in range(5):
        coef, r, _ = solve(f, t, events, mask)
        hot = (r - median_filter(r, 31, mode='nearest')) > 6 * s
        mask = np.ones(len(t), bool)
        for i in np.nonzero(hot)[0]:
            mask[max(i - 1, 0) : i + 12] = False
        n = 15
        wgt = np.convolve(mask.astype(float), np.ones(n) / n, 'same')
        sm = np.convolve(np.where(mask, r, 0.0), np.ones(n) / n, 'same') / np.maximum(wgt, 0.2)
        sm[wgt < 0.6] = 0.0
        if events:
            for e in events:  # not on top of an event already fitted
                sm[np.abs(t - e[0]) < 0.012] = 0.0
        i = np.argmin(sm)
        if sm[i] > -8 * s / np.sqrt(n) or sm[i] > -1.2e-3:
            break
        trial = events + [(t[i], 80.0, 0.3)]

        def res(p):
            ev = [tuple(p[3 * k : 3 * k + 3]) for k in range(len(trial))]
            return solve(f, t, ev, mask)[1][mask]

        p0 = np.ravel(trial)
        xs = np.tile([2e-3, 8.0, 0.2], len(trial))
        lo = np.concatenate([[e[0] - 0.03, 50.0, 0.0] for e in trial])
        hi = np.concatenate([[e[0] + 0.03, 145.0, 0.9] for e in trial])
        fit = least_squares(res, p0, x_scale=xs, bounds=(lo, hi), max_nfev=40)
        trial = [tuple(fit.x[3 * k : 3 * k + 3]) for k in range(len(trial))]
        c_, _, _ = solve(f, t, trial, mask)
        if c_[ORDER + 1 :].min() < 1.2e-3:
            break
        events = trial
    return events, mask


exposures = sorted(
    {
        re.sub(r'-seg.*', '', f.split('sums_trappist1_')[1])
        for f in glob.glob('runs/prism_multi/sums/*.npz')
    }
)
results = []
for ex in exposures:
    sums, t, first, med, rows, cols, center = load(ex)
    use = first >= 500
    sums, t = sums[use], t[use]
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
    wl30, _ = C.read_weights(mean_sum, pk < 30e3, int(rsel.sum()), 27.9)
    flux_l = (s_corr * wl30[None]).sum(1)
    al, bl, _ = C.response_factor(mean_sum, wl30, (pk < 30e3).sum(0))
    flux_s = (sums * ws[None]).sum(1)
    good = np.isfinite(wl) & np.isfinite(var) & (cols < 330)
    white = flux[:, good & (wl > 0.8) & (wl < 3.5)].sum(1)
    events, mask = find_events(white, t)
    f = white / np.median(white)
    coef, r, _ = solve(f, t, events, mask)
    # bins
    for k_ev, ev in enumerate(events):
        pass
    deps, errs, depss, depl = [], [], [], []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = good & (wl >= lo) & (wl < hi)
        if not m.any():
            (
                deps.append([np.nan] * len(events)),
                errs.append([np.nan] * len(events)),
                depss.append([np.nan] * len(events)),
            )
            depl.append([np.nan] * len(events))
            continue
        kap = a[m].sum() / b[m].sum()
        fb = flux[:, m].sum(1)
        fb = fb / np.median(fb)
        c_, r_, A = solve(fb, t, events, mask)
        cov = np.linalg.pinv(A[mask].T @ A[mask]) * np.var(r_[mask])
        be = C.beta_factor(r_[mask])
        n0 = ORDER + 1
        deps.append(list(c_[n0:] / kap))
        errs.append(list(np.sqrt(np.diag(cov))[n0:] * be))
        fs_ = flux_s[:, m].sum(1)
        fs_ = fs_ / np.median(fs_)
        cs, _, _ = solve(fs_, t, events, mask)
        depss.append(list(cs[n0:]))
        fl = flux_l[:, m].sum(1)
        fl = fl / np.median(fl)
        cl, _, _ = solve(fl, t, events, mask)
        depl.append(list(cl[n0:] / (al[m].sum() / bl[m].sum())))
    deps, errs, depss, depl = np.array(deps), np.array(errs), np.array(depss), np.array(depl)
    for k_ev, ev in enumerate(events):
        a_p = ev[1] / PER
        depth = coef[ORDER + 1 + k_ev]
        results.append(
            dict(
                ex=ex,
                tc=ev[0],
                aP=a_p,
                b=ev[2],
                depth=depth,
                spec=deps[:, k_ev],
                err=errs[:, k_ev],
                slopes=depss[:, k_ev],
                K=sums.shape[1],
                reads=float(np.median(reads[(wl > 1.05) & (wl < 1.3)])),
                rms=float(np.std(r[mask])),
                low=depl[:, k_ev],
            )
        )
    print(
        f'{ex}: K {sums.shape[1]}, {len(t)} blocks, masked {(~mask).sum()}, rms '
            f'{1e6 * np.std(r[mask]):.0f} ppm, events: '
        + '; '.join(
            f't {e[0]:.3f} a/P {e[1] / PER:.1f} b {e[2]:.2f} depth {1e6 * coef[ORDER + 1 + i]:.0f}'
            for i, e in enumerate(events)
        ),
        flush=True,
    )
# planet from depth and duration; periods as a check of the two planets with many events
print('events', len(results))
EXPECT = {
    'b': (11.4, 7900),
    'c': (9.5, 7700),
    'd': (9.6, 3750),
    'e': (7.8, 5200),
    'f': (6.8, 6700),
    'g': (5.7, 8100),
    'h': (5.9, 3500),
}
for r in results:
    r['guess'] = min(
        EXPECT,
        key=lambda k: (
            abs(np.log(r['aP'] / EXPECT[k][0])) / 0.12
            + abs(np.log(max(1e6 * r['depth'], 300.0) / EXPECT[k][1])) / 0.08
        ),
    )
    if r['rms'] > 4e-4 or abs(np.log(max(1e6 * r['depth'], 300.0) / EXPECT[r['guess']][1])) > 0.25:
        r['guess'] = '?'
for pl in ('b', 'e'):
    ev = [r['tc'] for r in results if r['guess'] == pl]
    per = PLANETS[pl][2]
    ph = np.array([((x - ev[0] + per / 2) % per) - per / 2 for x in ev]) * 24 * 60
    print(
        f'  planet {pl}: {len(ev)} events; times on its period, rms about the median '
            f'{np.std(ph - np.median(ph)):.0f} min'
    )
c = 0.5 * (EDGES[:-1] + EDGES[1:])
sat = (c > 1.0) & (c < 1.32)
adj = ((c > 0.76) & (c < 1.0)) | ((c > 1.32) & (c < 1.64))
print('event: planet, a/P, depth, saturated band minus neighbours, estimator / slopes only (ppm)')
per_planet = {}
for r in results:
    wd = 1 / r['err'] ** 2
    v = np.nansum(r['spec'][sat] * wd[sat]) / np.nansum(wd[sat]) - np.nansum(
        r['spec'][adj] * wd[adj]
    ) / np.nansum(wd[adj])
    vs = np.nansum(r['slopes'][sat] * wd[sat]) / np.nansum(wd[sat]) - np.nansum(
        r['slopes'][adj] * wd[adj]
    ) / np.nansum(wd[adj])
    e = np.sqrt(1 / np.nansum(wd[sat]) + 1 / np.nansum(wd[adj]))
    r['band'] = (v, e, vs)
    bad = r['guess'] == '?'
    print(
        f"  {r['ex']} t {r['tc']:.3f}: {r['guess']} a/P {r['aP']:.1f} depth {1e6 * r['depth']:.0f}; {1e6 * v:+5.0f} +- {1e6 * e:3.0f} / {1e6 * vs:+5.0f}; K {r['K']} reads {r['reads']:.0f}"
    )
    if not bad:
        per_planet.setdefault(r['guess'], []).append(r)
print(
    'per planet: repeatability of spectrum minus own level (0.16 um bins), and weighted band '
        'difference'
)
stack = {}
for pl, rs in sorted(per_planet.items()):
    d = np.array([r['spec'] for r in rs])
    e = np.array([r['err'] for r in rs])
    wmean = lambda v, w: np.nansum(v * w) / np.nansum(w)
    lev = np.array([np.nansum(x / y**2) / np.nansum(1 / y**2) for x, y in zip(d, e)])[:, None]
    dd = d - lev
    w = 1 / e**2
    mean = np.nansum(dd * w, axis=0) / np.nansum(w, axis=0)
    chi = ((dd - mean) / e) ** 2
    band = np.array([r['band'] for r in rs])
    wb = 1 / band[:, 1] ** 2
    dof = np.isfinite(chi).sum() - np.isfinite(mean).sum() - len(rs)
    print(
        f"  {pl}: {len(rs)} events; repeatability chi2/dof {np.nansum(chi) / max(dof, 1):.2f}; in the saturated band {np.nansum(chi[:, sat]) / max(np.isfinite(chi[:, sat]).sum() - sat.sum(), 1):.2f}; "
        f"band minus neighbours {1e6 * wmean(band[:, 0], wb):+.0f} +- {1e6 / np.sqrt(wb.sum()):.0f} (slopes {1e6 * wmean(band[:, 2], wb):+.0f}); mean error per bin in the band {1e6 * np.nanmedian(1 / np.sqrt(np.nansum(w[:, sat], axis=0))):.0f} ppm",
        flush=True,
    )
    stack[pl] = np.c_[c, mean, 1 / np.sqrt(np.nansum(w, axis=0))]
print(
    'paired test: depth with reads below 53 kDN minus reads below 30 kDN, saturated band and '
        'control band, per planet'
)
ctrl = (c > 1.64) & (c < 2.2)
for pl, rs in sorted(per_planet.items()):
    for nm, band_ in (('saturated', sat), ('control 1.64-2.2', ctrl)):
        vals = []
        for r in rs:
            wd = 1 / r['err'][band_] ** 2
            vals.append(np.nansum((r['spec'][band_] - r['low'][band_]) * wd) / np.nansum(wd))
        vals = 1e6 * np.array(vals)
        print(
            f'  {pl} {nm:18s}: mean {vals.mean():+6.0f} rms {vals.std():5.0f} (n {len(vals)})',
            flush=True,
        )
print(
    'saturated minus control band scatter between events compared with its noise, and '
        'control-only pair 1.64-2.2 minus 2.2-3.0'
)
ctrl2 = (c > 2.2) & (c < 3.0)
for pl, rs in sorted(per_planet.items()):
    if len(rs) < 4:
        continue

    def d(a_, b_, key='spec'):
        out, er = [], []
        for r in rs:
            wa, wb = 1 / r['err'][a_] ** 2, 1 / r['err'][b_] ** 2
            out.append(
                np.nansum(r[key][a_] * wa) / np.nansum(wa)
                - np.nansum(r[key][b_] * wb) / np.nansum(wb)
            )
            er.append(np.sqrt(1 / np.nansum(wa) + 1 / np.nansum(wb)))
        return 1e6 * np.array(out), 1e6 * np.array(er)

    v1, e1 = d(sat, ctrl)
    v2, e2 = d(ctrl, ctrl2)
    v3, e3 = d(adj, ctrl)
    print(
        f'  {pl}: saturated-control rms {v1.std():4.0f} (noise {np.median(e1):3.0f}); '
            f'neighbours-control rms {v3.std():4.0f} (noise {np.median(e3):3.0f}); '
                f'control-control rms {v2.std():4.0f} (noise {np.median(e2):3.0f})',
        flush=True,
    )
np.savez(
    B + 'e2_events.npz',
    edges=EDGES,
    **{f'stack_{k}': v for k, v in stack.items()},
    specs=np.array([r['spec'] for r in results]),
    errs=np.array([r['err'] for r in results]),
    meta=json.dumps(
        [
            {k: r[k] for k in ('ex', 'tc', 'aP', 'guess')}
            | {'depth': float(r['depth']), 'ph_off': r.get('ph_off')}
            for r in results
        ]
    ),
)
