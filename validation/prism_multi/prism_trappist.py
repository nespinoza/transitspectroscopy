"""TRAPPIST-1 transits from the column sums of prism_reduce_sums.py.

Each visit may hold several transits. Stages (run from validation/, in order):
  python prism_trappist.py prepare   flux per block and column, flares, events found in the white light
  python prism_trappist.py shapes    one duration shape and white limb darkening per planet, all transits
  python prism_trappist.py ld        limb darkening per wavelength band, shared by all planets
  python prism_trappist.py spectra   depth per transit and bin, and per planet
Products in runs/prism_multi/trappist/.
"""

import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import least_squares, minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_colsum_lc as C  # noqa: E402

OUT = Path('runs/prism_multi/trappist')
ORDER = 2
PER = 10.0  # nominal: the shape depends on a/P, not on P, for these wide orbits
EXPECT = {
    'b': (11.4, 7900),
    'c': (9.5, 7700),
    'd': (9.6, 3750),
    'e': (7.8, 5200),
    'f': (6.8, 6700),
    'g': (5.7, 8100),
    'h': (5.9, 3500),
}
MAX_RMS = 4e-4  # white-light residual per block above which a visit is not trusted
EDGES = np.round(np.arange(0.60, 4.3201, 0.08), 2)
LD_BANDS = np.array([0.6, 0.9, 1.2, 1.6, 2.0, 2.6, 3.4, 4.32])


def exposures():
    return sorted(
        {
            re.sub(r'-seg.*', '', f.split('sums_trappist1_')[1])
            for f in glob.glob('runs/prism_multi/sums/*.npz')
        }
    )


def visit_flux(ex, skip=500, xmax=53e3):
    a = [
        np.load(f) for f in sorted(glob.glob(f'runs/prism_multi/sums/sums_trappist1_{ex}-seg*.npz'))
    ]
    sums = np.concatenate([x['sums'] for x in a])
    t = np.concatenate([x['mid_time'] for x in a])
    first = np.concatenate([x['first_int'] for x in a])
    med, rows, cols, center = a[0]['med'], a[0]['rows'], a[0]['cols'], int(a[0]['center'])
    use = first >= skip
    sums, t = sums[use], t[use]
    wl = C.wavelengths(cols)
    rsel = np.abs(rows - center) <= 5
    peak = med[:, rsel].max(1)
    pk = np.maximum(np.maximum(peak, np.roll(peak, 1, 1)), np.roll(peak, -1, 1))
    allowed = pk < xmax
    s = C.remove_zero_drift(sums, med[-1, rsel].max(0), cols)
    mean_sum = np.median(s, axis=0)
    w, var = C.read_weights(mean_sum, allowed, int(rsel.sum()), 27.9)
    flux = (s * w[None]).sum(1)
    ra, rb, tau = C.response_factor(mean_sum, w, allowed.sum(0))
    # trace position: flux-weighted row in the first read, core columns
    core = (cols > 90) & (cols < 135)
    prof = med[0][:, core].sum(1)
    centroid = float((rows * prof).sum() / prof.sum())
    return dict(
        t=t,
        flux=flux.astype(np.float32),
        wl=wl,
        cols=cols,
        ra=ra,
        rb=rb,
        tau=tau,
        good=np.isfinite(wl) & np.isfinite(var) & (cols < 330),
        reads=allowed.sum(0),
        k=sums.shape[1],
        centroid=centroid,
    )


def shape(t, t0, ap, b, q1, q2, rp=0.07):
    a = max(ap * PER, 1.5)
    inc = np.degrees(np.arccos(min(abs(b), 0.98 * a) / a))
    return (1 - C.transit_model(t, t0, rp, PER, a, inc, q1, q2)) / rp**2


def baseline(t):
    x = (t - t.mean()) / (t.max() - t.min())
    return np.stack([x**k for k in range(ORDER + 1)], 1)


def solve(f, t, shapes, mask, extra=None):
    """Baseline polynomial, extra regressors (their coefficients come next) and transit shapes (last)."""
    base = baseline(t) if extra is None else np.c_[baseline(t), extra]
    A = np.c_[base, -shapes * np.median(f[mask])] if shapes.shape[1] else base
    coef = np.linalg.lstsq(A[mask], f[mask], rcond=None)[0]
    return coef, f - A @ coef, A


def dispersion_drift(v, smooth=5):
    """Shift of the spectrum along the dispersion per block, in columns, and its mean offset from a
    reference spectrum if given. From the log-flux change projected on the log-flux gradient, after
    removing a smooth function of column (real brightness and colour changes)."""
    flux = v['flux'].astype(float)
    cols = v['cols']
    m = np.median(flux, axis=0)
    sel = (cols > 70) & (cols < 300) & (m > 500)
    lnm = np.log(np.maximum(m, 1.0))
    g = np.gradient(lnm)
    x = (cols[sel] - cols[sel].mean()) / 100.0
    P = np.stack([x**k for k in range(4)], 1)
    Q = np.eye(sel.sum()) - P @ np.linalg.pinv(P)
    gs = Q @ g[sel]
    r = np.log(np.maximum(flux[:, sel], 1.0)) - lnm[sel]
    dx = (r @ Q @ gs) / (gs @ gs)
    return median_filter(dx, smooth, mode='nearest') - np.median(dx)


def find_events(f, t, q1=0.15, q2=0.3):
    mask = np.ones(len(t), bool)
    events = []
    s = 1.4826 * np.median(np.abs(np.diff(f))) / np.sqrt(2)
    sh = lambda ev: (
        np.stack([shape(t, e[0], e[1], e[2], q1, q2) for e in ev], 1)
        if ev
        else np.zeros((len(t), 0))
    )
    for _ in range(5):
        _, r, _ = solve(f, t, sh(events), mask)
        hot = (r - median_filter(r, 31, mode='nearest')) > 6 * s
        mask = np.ones(len(t), bool)
        for i in np.nonzero(hot)[0]:
            mask[max(i - 1, 0) : i + 12] = False
        n = 15
        wgt = np.convolve(mask.astype(float), np.ones(n) / n, 'same')
        sm = np.convolve(np.where(mask, r, 0.0), np.ones(n) / n, 'same') / np.maximum(wgt, 0.2)
        sm[wgt < 0.6] = 0.0
        for e in events:
            sm[np.abs(t - e[0]) < 0.012] = 0.0
        i = np.argmin(sm)
        if sm[i] > -8 * s / np.sqrt(n) or sm[i] > -1.2e-3:
            break
        trial = events + [(t[i], 8.0, 0.3)]

        def res(p):
            ev = [tuple(p[3 * k : 3 * k + 3]) for k in range(len(trial))]
            return solve(f, t, sh(ev), mask)[1][mask]

        lo = np.concatenate([[e[0] - 0.03, 5.0, 0.0] for e in trial])
        hi = np.concatenate([[e[0] + 0.03, 14.5, 0.9] for e in trial])
        fit = least_squares(
            res,
            np.ravel(trial),
            x_scale=np.tile([2e-3, 0.8, 0.2], len(trial)),
            bounds=(lo, hi),
            max_nfev=40,
        )
        trial = [tuple(fit.x[3 * k : 3 * k + 3]) for k in range(len(trial))]
        if solve(f, t, sh(trial), mask)[0][ORDER + 1 :].min() < 1.2e-3:
            break
        events = trial
    return events, mask, s


def name_event(ap, depth):
    pl = min(
        EXPECT,
        key=lambda k: (
            abs(np.log(ap / EXPECT[k][0])) / 0.12
            + abs(np.log(max(1e6 * depth, 300.0) / EXPECT[k][1])) / 0.08
        ),
    )
    return pl if abs(np.log(max(1e6 * depth, 300.0) / EXPECT[pl][1])) < 0.25 else '?'


def prepare():
    visits = {}
    for ex in exposures():
        v = visit_flux(ex)
        m = v['good'] & (v['wl'] > 0.8) & (v['wl'] < 3.5)
        white = v['flux'][:, m].sum(1).astype(float)
        f = white / np.median(white)
        events, mask, s = find_events(f, v['t'])
        sh = (
            np.stack([shape(v['t'], *e, 0.15, 0.3) for e in events], 1)
            if events
            else np.zeros((len(f), 0))
        )
        coef, r, _ = solve(f, v['t'], sh, mask)
        deps = coef[ORDER + 1 :]
        names = [name_event(e[1], d) for e, d in zip(events, deps)]
        v.update(
            mask=mask,
            events=[list(map(float, e)) for e in events],
            names=names,
            depths=deps,
            rms=float(np.std(r[mask])),
            noise=float(s),
        )
        np.savez(
            OUT / f'visit_{ex}.npz',
            **{k: x for k, x in v.items() if k not in ('events', 'names')},
            events=np.array(v['events']).reshape(-1, 3),
            names=json.dumps(names),
        )
        print(
            f"{ex}: K {v['k']} blocks {len(f)} masked {(~mask).sum()} rms {1e6 * v['rms']:.0f} (white noise {1e6 * s:.0f}) centroid "
            f"{v['centroid']:.3f}: "
            + '; '.join(
                f'{n} t {e[0]:.3f} a/P {e[1]:.1f} b {e[2]:.2f} {1e6 * d:.0f}'
                for n, e, d in zip(names, events, deps)
            ),
            flush=True,
        )


def load_visits():
    out = {}
    for f in sorted(OUT.glob('visit_*.npz')):
        d = np.load(f)
        v = {k: d[k] for k in d.files if k != 'names'}
        v['names'] = json.loads(str(d['names']))
        v['ex'] = f.stem[6:]
        if (OUT / 'shifts.json').exists():  # the spectrum sits at another column in this visit
            sh = json.load(open(OUT / 'shifts.json')).get(v['ex'], 0.0)
            ok = np.isfinite(v['wl'])
            v['wl'] = np.where(ok, np.interp(v['cols'] - sh, v['cols'][ok], v['wl'][ok]), np.nan)
        # events on top of each other can't be told apart: not named
        tc = v['events'][:, 0] if len(v['events']) else np.zeros(0)
        v['names'] = [
            n if np.sum(np.abs(tc - tc[i]) < 0.025) == 1 else '?' for i, n in enumerate(v['names'])
        ]
        for k in ('rms', 'noise', 'centroid', 'tau', 'k'):
            v[k] = float(v[k])
        out[v['ex']] = v
    return out


def shapes():
    """One a/P, b and white q1, q2 per planet; a time per transit; the others in a visit held."""
    visits = load_visits()
    white = {}
    for ex, v in visits.items():
        m = v['good'] & (v['wl'] > 0.8) & (v['wl'] < 3.5)
        w = v['flux'][:, m].sum(1).astype(float)
        white[ex] = w / np.median(w)
    pars = {pl: dict(ap=EXPECT[pl][0], b=0.4, q1=0.15, q2=0.3) for pl in EXPECT}
    times = {(ex, i): e[0] for ex, v in visits.items() for i, e in enumerate(v['events'])}

    def event_shape(ex, i, t):
        pl = visits[ex]['names'][i]
        e = visits[ex]['events'][i]
        if pl == '?':
            return shape(t, times[(ex, i)], e[1], e[2], 0.15, 0.3)
        p = pars[pl]
        return shape(
            t, times[(ex, i)], p['ap'], p['b'], p['q1'], p['q2'], np.sqrt(EXPECT[pl][1] * 1e-6)
        )

    for sweep in range(2):
        for pl in EXPECT:
            ev = [
                (ex, i)
                for ex, v in visits.items()
                for i, n in enumerate(v['names'])
                if n == pl and v['rms'] < MAX_RMS
            ]
            if len(ev) < 1:
                continue
            exs = sorted({e[0] for e in ev})

            def res(p):
                pars[pl].update(ap=p[0], b=p[1], q1=p[2], q2=p[3])
                for (ex, i), t0 in zip(ev, p[4:]):
                    times[(ex, i)] = t0
                out = []
                for ex in exs:
                    v = visits[ex]
                    sh = np.stack([event_shape(ex, j, v['t']) for j in range(len(v['names']))], 1)
                    out.append(solve(white[ex], v['t'], sh, v['mask'])[1][v['mask']] / v['noise'])
                return np.concatenate(out)

            p0 = np.r_[
                pars[pl]['ap'],
                pars[pl]['b'],
                pars[pl]['q1'],
                pars[pl]['q2'],
                [times[e] for e in ev],
            ]
            lo = np.r_[5.0, 0.0, 0.005, 0.01, [times[e] - 0.02 for e in ev]]
            hi = np.r_[14.5, 0.9, 0.9, 0.99, [times[e] + 0.02 for e in ev]]
            f = least_squares(
                res,
                p0,
                bounds=(lo, hi),
                x_scale=np.r_[0.5, 0.2, 0.1, 0.2, np.full(len(ev), 1e-3)],
                max_nfev=25,
                diff_step=1e-4,
            )
            res(f.x)
            print(
                f"sweep {sweep} planet {pl}: {len(ev)} transits, a/P {f.x[0]:.2f} b {f.x[1]:.2f} q1 {f.x[2]:.3f} q2 {f.x[3]:.3f}; "
                f'whitened rms {f.fun.std():.2f}',
                flush=True,
            )
    json.dump(
        dict(pars=pars, times={f'{k[0]}|{k[1]}': float(x) for k, x in times.items()}),
        open(OUT / 'shapes.json', 'w'),
        indent=1,
    )


def load_shapes():
    d = json.load(open(OUT / 'shapes.json'))
    return d['pars'], {(k.split('|')[0], int(k.split('|')[1])): x for k, x in d['times'].items()}


def visit_shapes(v, pars, times, q=None):
    out = []
    for i, n in enumerate(v['names']):
        e = v['events'][i]
        t0 = times[(v['ex'], i)]
        if n == '?':
            out.append(shape(v['t'], t0, e[1], e[2], *(q or (0.15, 0.3))))
        else:
            p = pars[n]
            out.append(
                shape(
                    v['t'],
                    t0,
                    p['ap'],
                    p['b'],
                    *(q or (p['q1'], p['q2'])),
                    np.sqrt(EXPECT[n][1] * 1e-6),
                )
            )
    return np.stack(out, 1) if out else np.zeros((len(v['t']), 0))


def band_flux(v, lo, hi):
    m = v['good'] & (v['wl'] >= lo) & (v['wl'] < hi)
    if not m.any():
        return None, None
    f = v['flux'][:, m].sum(1).astype(float)
    return f / np.median(f), v['ra'][m].sum() / v['rb'][m].sum()


def fit_ld():
    visits = {k: v for k, v in load_visits().items() if v['rms'] < MAX_RMS and len(v['names'])}
    pars, times = load_shapes()
    table = []
    for lo, hi in zip(LD_BANDS[:-1], LD_BANDS[1:]):
        data = [(v, band_flux(v, lo, hi)[0]) for v in visits.values()]

        def cost(p):
            if not (0.001 < p[0] < 0.95 and 0.01 < p[1] < 0.99):
                return 1e12
            c = 0.0
            for v, f in data:
                r = solve(f, v['t'], visit_shapes(v, pars, times, (p[0], p[1])), v['mask'])[1][
                    v['mask']
                ]
                c += np.sum(r**2) / np.var(np.diff(f[v['mask']])) * 2
            return c

        best = min(
            (
                minimize(
                    cost, s, method='Nelder-Mead', options=dict(maxiter=120, xatol=2e-3, fatol=1e-2)
                )
                for s in ((0.15, 0.3), (0.4, 0.2))
            ),
            key=lambda r: r.fun,
        )
        table.append((0.5 * (lo + hi), best.x[0], best.x[1], best.fun))
        print(
            f'band {lo}-{hi}: q1 {best.x[0]:.3f} q2 {best.x[1]:.3f} cost {best.fun:.0f}', flush=True
        )
    np.save(OUT / 'ld.npy', np.array(table))


def slow_noise(visits, times, pars, edges, rows):
    """Per transit and bin, the scatter of fake transits in the same visit, relative to 2.2-3.0 um: slow
    noise that the white-noise errors miss. Visits without room: the median over visits."""
    centres = 0.5 * (edges[:-1] + edges[1:])
    per_visit = {}
    for ex, v in visits.items():
        t = v['t']
        keep = v['mask'].copy()
        for i in range(len(v['names'])):
            keep &= np.abs(t - times[(ex, i)]) > 0.035
        idx = np.nonzero(keep)[0]
        segs = np.split(idx, np.nonzero(np.diff(idx) > 3)[0] + 1)
        ref, _ = band_flux(v, 2.2, 3.0)
        out = np.full(len(centres), np.nan)
        for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            f, _ = band_flux(v, lo, hi)
            if f is None:
                continue
            f = f / ref
            d = []
            for seg in segs:
                ts = t[seg]
                if len(seg) < 25 or ts[-1] - ts[0] < 0.1:
                    continue
                x = (ts - ts.mean()) / (ts.max() - ts.min())
                step = max(int(0.01 / np.median(np.diff(ts))), 1)
                i0, i1 = np.searchsorted(ts, [ts[0] + 0.032, ts[-1] - 0.032])
                for tc in ts[i0:i1:step]:
                    box = np.exp(-0.5 * ((ts - tc) / 0.017) ** 4)
                    A = np.c_[np.ones_like(x), x, -box]
                    d.append(np.linalg.lstsq(A, f[seg], rcond=None)[0][-1])
            if len(d) >= 4:
                out[b] = 1.4826 * np.median(np.abs(np.array(d) - np.median(d)))
        per_visit[ex] = out
    fallback = np.nanmedian(np.array(list(per_visit.values())), axis=0)
    return np.array(
        [np.where(np.isfinite(per_visit[r['ex']]), per_visit[r['ex']], fallback) for r in rows]
    )


def spectra(edges=EDGES, tag='spectra', decorrelate=False):
    visits = {k: v for k, v in load_visits().items() if len(v['names'])}
    pars, times = load_shapes()
    ld = np.load(OUT / 'ld.npy')
    centres = 0.5 * (edges[:-1] + edges[1:])
    rows = []
    for ex, v in visits.items():
        n_ev = len(v['names'])
        dep = np.full((len(centres), n_ev), np.nan)
        err = np.full((len(centres), n_ev), np.nan)
        for b, (lo, hi, c) in enumerate(zip(edges[:-1], edges[1:], centres)):
            f, kap = band_flux(v, lo, hi)
            if f is None:
                continue
            q = (float(np.interp(c, ld[:, 0], ld[:, 1])), float(np.interp(c, ld[:, 0], ld[:, 2])))
            extra = dispersion_drift(v)[:, None] if decorrelate else None
            n0 = ORDER + 1 + (1 if decorrelate else 0)
            cf, r, A = solve(f, v['t'], visit_shapes(v, pars, times, q), v['mask'], extra)
            m = v['mask']
            cov = np.linalg.pinv(A[m].T @ A[m]) * np.var(r[m])
            dep[b] = cf[n0:] / kap
            err[b] = np.sqrt(np.diag(cov))[n0:] * C.beta_factor(r[m])
        for i in range(n_ev):
            rows.append(
                dict(
                    ex=ex,
                    i=i,
                    planet=v['names'][i],
                    tc=times[(ex, i)],
                    rms=v['rms'],
                    centroid=v['centroid'],
                    k=v['k'],
                    dep=dep[:, i],
                    err=err[:, i],
                    overlap=min(
                        [abs(times[(ex, i)] - times[(ex, j)]) for j in range(n_ev) if j != i]
                        or [9.0]
                    ),
                )
            )
    np.savez(
        OUT / f'{tag}.npz',
        edges=edges,
        dep=np.array([r['dep'] for r in rows]),
        err=np.array([r['err'] for r in rows]),
        slow=slow_noise(visits, times, pars, edges, rows),
        meta=json.dumps(
            [
                {k: r[k] for k in ('ex', 'i', 'planet', 'tc', 'rms', 'centroid', 'k', 'overlap')}
                for r in rows
            ]
        ),
    )
    c = centres
    sat = (c > 1.0) & (c < 1.32)
    clean = [r for r in rows if r['planet'] != '?' and r['rms'] < MAX_RMS]
    print(f'{len(rows)} transits; {len(clean)} clean and named')
    for pl in EXPECT:
        rs = [r for r in clean if r['planet'] == pl]
        if not rs:
            continue
        d = np.array([r['dep'] for r in rs])
        e = np.array([r['err'] for r in rs])
        w = 1 / e**2
        mean = np.nansum(d * w, axis=0) / np.nansum(w, axis=0)
        er = 1 / np.sqrt(np.nansum(w, axis=0))
        lev = np.nansum(d * w, axis=1) / np.nansum(w, axis=1)
        print(
            f"planet {pl}: {len(rs)} transits, white {1e6 * np.nanmean(lev):.0f} ppm (visit rms {1e6 * np.nanstd(lev):.0f}), median error of the mean per bin {1e6 * np.nanmedian(er):.0f}, "
            f"saturated band {1e6 * np.nanmedian(er[sat]):.0f}; blue to red: "
            + ' '.join(f'{1e6 * x:.0f}' for x in mean[::6]),
            flush=True,
        )
        np.savez(OUT / f'stack_{tag}_{pl}.npz', c=c, mean=mean, err=er)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    {
        'prepare': prepare,
        'shapes': shapes,
        'ld': fit_ld,
        'spectra': spectra,
        'spectra_dx': lambda: spectra(tag='spectra_dx', decorrelate=True),
    }[sys.argv[1]]()
