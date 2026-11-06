"""Best case for groups past the limit: if each bin's response were known perfectly, how much would the noise
fall? Also: does a column's response repeat between stars, as a calibration would need? For WASP-39, WASP-6
and one TRAPPIST-1 visit. Noise is point-to-point, per block, depth-equivalent (fraction/response).
Run from validation/. Output: runs/wasp39/juliet/above_limit3.txt.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_colsum_lc as C  # noqa: E402

OUT = Path('runs/wasp39/juliet')
L = C.own_curve('lamp')
EDGES = np.round(np.arange(0.60, 2.0801, 0.04), 2)
BANDS = ((0.86, 1.0), (1.0, 1.32), (1.32, 1.64), (1.64, 2.06))
lines = []


def state(target, directory, t0_guess=None):
    r = C.run(target, None, quiet=True, directory=directory)
    ramps, times, first, rows, cols, block = C.load_blocks(C.VISITS[target], directory)
    k = first >= 1000
    ramps, times = ramps[k], times[k]
    center = int(r['center'])
    rs = np.abs(rows - center) <= 5
    S = np.concatenate([L(c)[:, :, rs].sum(2) for c in np.array_split(ramps, 8)])
    q = np.median(ramps[:, 0][:, rs].max(1), axis=0)
    F = r['flux'].astype(float)
    orb = eval(str(r['orbit']))
    t0 = orb['t0']
    return dict(S=S, F=F, t=times, t0=t0, wl=r['wl'], cols=r['cols'], reads=r['reads'], kap=r['resp_a']/r['resp_b'],
                ra=r['resp_a'], rb=r['resp_b'], q=q, ng=S.shape[1])


def response(st, half=0.035, far=0.09):
    t, S, F = st['t'], st['S'], st['F']
    in_t, oot = np.abs(t - st['t0']) < half, np.abs(t - st['t0']) > far
    x = t - t.mean()
    Ao, Ai = np.c_[np.ones(oot.sum()), x[oot]], np.c_[np.ones(in_t.sum()), x[in_t]]
    dim = lambda A: 1 - np.mean(A[in_t]/(Ai @ np.linalg.lstsq(Ao, A[oot], rcond=None)[0]), axis=0)
    return np.stack([dim(S[:, g]) for g in range(st['ng'])])/(dim(F)/st['kap']), oot


def p2p(y):
    d = np.diff(y)
    return 1.4826*np.median(np.abs(d - np.median(d)))/np.sqrt(2)


def best_case(st, Rcol, oot, name):
    out = {b: [] for b in BANDS}
    wl = st['wl']
    good = np.isfinite(wl) & np.all(np.isfinite(st['F']), axis=0)
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = good & (wl >= lo) & (wl < hi)
        if not m.any():
            continue
        f = st['F'][:, m].sum(1)
        kb = st['ra'][m].sum()/st['rb'][m].sum()
        cur = (f/np.median(f[oot]) - 1)/kb
        comp = []
        for g in range(st['ng']):
            s_ = st['S'][:, g][:, m]
            wg = np.median(s_[oot], axis=0)
            Rb = (wg*Rcol[g, m]).sum()/wg.sum()
            sb = s_.sum(1)
            comp.append((sb/np.median(sb[oot]) - 1)/Rb)
        comp = np.array(comp)
        d_ = np.diff(comp[:, oot], axis=1)/np.sqrt(2)
        d_ = d_[:, np.abs(d_).max(0) < 5*1.4826*np.median(np.abs(d_))]
        cov = np.cov(d_)
        w = np.linalg.solve(cov, np.ones(st['ng']))
        w = w/w.sum()
        new = w @ comp
        last = comp[-1]
        c = 0.5*(lo + hi)
        for b in BANDS:
            if b[0] <= c < b[1]:
                out[b].append((p2p(cur[oot]), p2p(new[oot]), p2p(last[oot]), np.median(st['reads'][m])))
    lines.append(f'{name}: noise per block, 0.04 um bins (ppm): current, best combination of all groups with perfect response, last group alone; gain')
    for b, v in out.items():
        if v:
            a = np.array(v)
            lines.append(f'  {b[0]:.2f}-{b[1]:.2f} um (usable groups {np.median(a[:, 3]):.0f}): {1e6*np.median(a[:, 0]):5.0f} {1e6*np.median(a[:, 1]):5.0f} {1e6*np.median(a[:, 2]):5.0f}; noise ratio {np.median(a[:, 1]/a[:, 0]):.3f}')
    print('\n'.join(lines[-(1 + sum(bool(v) for v in out.values())):]), flush=True)


W = state('wasp39', 'runs/prism_multi/means')
R39, oot = response(W)
best_case(W, R39, oot, 'WASP-39 b')


def depth_noise(st, Rcol, oot, name):
    """Noise at the transit's timescale: residuals out of transit, binned over 30 and 120 blocks (a line
    per stretch), and a fake transit fitted at out-of-transit times. Weights from covariance at 30 blocks."""
    wl, t = st['wl'], st['t']
    good = np.isfinite(wl) & np.all(np.isfinite(st['F']), axis=0)
    rows_ = []
    x = t - t.mean()
    pre, post = np.nonzero((t - st['t0']) < -0.09)[0], np.nonzero((t - st['t0']) > 0.09)[0]

    def resid(y):
        out = []
        for seg in (pre, post):
            c = np.polyfit(x[seg], y[seg], 2)
            out.append(y[seg] - np.polyval(c, x[seg]))
        return out

    def binned(y, n):
        v = []
        for r_ in resid(y):
            m_ = len(r_)//n
            v.append(r_[:m_*n].reshape(m_, n).mean(1))
        return np.std(np.concatenate(v))

    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        c = 0.5*(lo + hi)
        m = good & (wl >= lo) & (wl < hi)
        if not m.any() or not (0.86 <= c < 2.06):
            continue
        f = st['F'][:, m].sum(1)
        kb = st['ra'][m].sum()/st['rb'][m].sum()
        cur = (f/np.median(f[oot]) - 1)/kb
        comp = []
        for g in range(st['ng']):
            s_ = st['S'][:, g][:, m]
            wg = np.median(s_[oot], axis=0)
            sb = s_.sum(1)
            comp.append((sb/np.median(sb[oot]) - 1)/((wg*Rcol[g, m]).sum()/wg.sum()))
        comp = np.array(comp)
        res = [np.concatenate(resid(comp[g])) for g in range(st['ng'])]
        n30 = len(res[0])//30
        rb = np.array([r_[:n30*30].reshape(n30, 30).mean(1) for r_ in res])
        w = np.linalg.solve(np.cov(rb), np.ones(st['ng']))
        w = w/w.sum()
        new = w @ comp
        rows_.append((c, binned(cur, 1), binned(new, 1), binned(cur, 30), binned(new, 30), binned(cur, 120), binned(new, 120), np.abs(w).max()))
    a = np.array(rows_)
    lines.append(f'{name}: noise (ppm), current and all groups with perfect response, median over bins; 1, 30 (14 min), 120 blocks (55 min)')
    for b in BANDS:
        mm = (a[:, 0] >= b[0]) & (a[:, 0] < b[1])
        if mm.any():
            v = 1e6*np.median(a[mm], axis=0)
            lines.append(f'  {b[0]:.2f}-{b[1]:.2f} um: 1 block {v[1]:4.0f} {v[2]:4.0f}; 30 blocks {v[3]:4.0f} {v[4]:4.0f}; 120 blocks {v[5]:4.0f} {v[6]:4.0f}; ratio at 30 {np.median(a[mm, 4]/a[mm, 3]):.2f}, at 120 {np.median(a[mm, 6]/a[mm, 5]):.2f}; largest weight {np.median(a[mm, 7]):.2f}')
    print('\n'.join(lines[-5:]), flush=True)


depth_noise(W, R39, oot, 'WASP-39 b')
W6 = state('wasp6', 'runs/prism_multi')
R6, oot6 = response(W6)
best_case(W6, R6, oot6, 'WASP-6 b')
c39, c6 = W['cols'], W6['cols']
com, i39, i6 = np.intersect1d(c39, c6, return_indices=True)
lines.append('column response WASP-39 against WASP-6, columns with fewer than 4 usable groups in both: group, r, rms difference; and how many share a usable-group count')
for lo, hi in ((60, 89), (89, 105), (105, 121), (121, 140)):
    m = (com >= lo) & (com < hi)
    row = []
    for g in (2, 3):
        a, b = R39[g, i39][m], R6[g, i6][m]
        g_ = np.isfinite(a) & np.isfinite(b)
        row.append(f'group {g + 1}: r {np.corrcoef(a[g_], b[g_])[0, 1]:+.2f}, rms {np.std(a[g_] - b[g_]):.3f} (WASP-39 alone {np.std(a[g_]):.3f})')
    lines.append(f'  cols {lo}-{hi}: same usable groups {np.mean(W["reads"][i39][m] == W6["reads"][i6][m]):.2f}; ' + ' | '.join(row))
print('\n'.join(lines[-5:]), flush=True)
# TRAPPIST-1: a rough best case, response borrowed by charge from WASP-39, for the noise only
T = state('trappist1a', 'runs/prism_multi/means')
Rt = np.ones((T['ng'], len(T['cols'])))
for g in range(T['ng']):
    for j in range(len(T['cols'])):
        d_ = np.abs(np.log(np.maximum(W['q'], 1.)) - np.log(max(T['q'][j], 1.)))
        n_ = np.argsort(d_)[:15]
        Rt[g, j] = np.nanmedian(R39[g, n_])
oot_t = np.ones(len(T['t']), bool)
best_case(T, Rt, oot_t, 'TRAPPIST-1, program 1331 visit, response borrowed from WASP-39 (noise bound only)')
(OUT/'above_limit3.txt').write_text('\n'.join(lines) + '\n')
