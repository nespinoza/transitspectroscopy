"""E1: does each column's own measured slope correct the column-to-column scatter? Depth/kappa with
kappa = A/B of prism_colsum_lc.response_factor. Against SOSS at the PRISM resolution, per bin
and per column. Run from validation/.
"""

import sys, json

import numpy as np

sys.path.insert(0, 'prism_multi')
sys.path.insert(0, 'prism_multi/brainstorm')
import prism_colsum_lc as C
import soss_fine as S

RANGES = ((0.6, 2.06), (0.86, 2.06), (1.0, 1.7), (2.06, 2.8))
fine = np.load(S.OUT)['fine']
wide = np.load(C.WIDE_LD)
ok = np.isfinite(wide['centres']) & np.isfinite(wide['q1'])


def stats(edges, depth, error, truth, label):
    wl = 0.5 * (edges[:-1] + edges[1:])
    out = []
    for lo, hi in RANGES:
        m = (wl > lo) & (wl < hi) & np.isfinite(depth) & np.isfinite(truth[:, 0])
        r = 1e6 * (depth[m] - truth[m, 0])
        c = r - np.polyval(np.polyfit(wl[m], r, 3), wl[m])
        e = 1e6 * np.hypot(error[m], truth[m, 1])
        out.append(
            f'{lo}-{hi}: mean {r.mean():5.0f} rms {r.std():4.0f} cubic {c.std():4.0f} exp '
            f'{np.median(e):3.0f} chi2 {np.sum(c**2 / e**2):4.0f}/{m.sum() - 4}'
        )
    print(f'{label:34s} ' + ' | '.join(out), flush=True)


for xmax in (53e3, 50e3, 46e3, 40e3):
    r = C.run('wasp39', None, xmax=xmax, quiet=True)
    t = S.truth_for_bins(r['edges'], r['wl'], np.median(r['flux'], axis=0), 2.0, fine)
    print(
        f'xmax {xmax / 1e3:.0f} kDN, tau {r["tau"]:.4f}, kappa percentiles (saturated range) '
        f'{np.round(np.nanpercentile(r["kappa"][:37], [5, 50, 95]), 3)}'
    )
    stats(r['edges'], r['depth'], r['error'], t, 'column sum')
    stats(r['edges'], r['depth'] / r['kappa'], r['error'] / r['kappa'], t, 'column sum / kappa')
    # per column
    orb = json.loads(r['orbit'])
    wl, flux = r['wl'], r['flux']
    x = np.nonzero((wl > 0.75) & (wl < 2.0))[0]
    d, tr, k = [], [], []
    for j in x:
        c = wl[j]
        q1, q2 = (np.interp(c, wide['centres'][ok], wide[n][ok]) for n in ('q1', 'q2'))
        d.append(C.fit_bin(flux[:, j], r['times'], orb, C.ORBITS['wasp39']['per'], q1, q2, 1)[0])
        wt = np.zeros(len(wl))
        wt[j] = 1.0
        tr.append(S.truth_for_bins(np.array([c - 1e-3, c + 1e-3]), wl, wt, 2.0, fine)[0, 0])
        k.append(r['resp_a'][j] / r['resp_b'][j])
    d, tr, k, xc = np.array(d), np.array(tr), np.array(k), wl[x]
    for name, y in (('raw', d), ('/kappa', d / k)):
        res = 1e6 * (y - tr)
        res = res - np.polyval(np.polyfit(xc, res, 3), xc)
        print(
            f'   per column {name}: rms about cubic {res.std():.0f}, lag-1 autocorrelation '
            f'{np.corrcoef(res[1:], res[:-1])[0, 1]:+.2f}'
        )
    print('   corr(raw residual, kappa)', round(float(np.corrcoef(1e6 * (d - tr), k)[0, 1]), 2))
