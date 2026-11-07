"""Per-pixel curves for the core pixels, learned from other stars, tested on held-out WASP-39 with no factor.
For each pixel: L(x) + SC (a u^2 + b u^3) = rate_v t, one rate per visit, over usable groups of visits with the
trace on row 15. Only the pixel's departure from its neighbouring columns is applied, so the mean behaviour,
including charge lost to neighbours, stays in the shared curve. Checks: fits from two disjoint sets of visits
must agree; the applied map must remove the factor's column pattern; depths against SOSS with no factor.
Run from validation/. Output: runs/prism_multi/pixel/core_curves.txt, core_curves.npz.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'brainstorm'))
import prism_colsum_lc as C  # noqa: E402
import soss_fine as S  # noqa: E402

OUT = Path('runs/prism_multi/pixel')
SC = 6e4
L0 = C.own_curve('lamp')
TAU = -0.0048
lines = []


def log(s):
    lines.append(s)
    print(s, flush=True)


MEANS = ('wasp39', 'trappist1a', 'trappist1b', 'trappist1c', 'trappist1d')
vis = {}
for k, v in C.VISITS.items():
    d = 'runs/prism_multi/means' if k in MEANS else 'runs/prism_multi'
    ramps, times, first, rows, cols, block = C.load_blocks(v, d)
    keep = first >= 1000
    m = np.median(ramps[keep][:200], axis=0)
    prof = np.median(m[0][:, (cols > 80) & (cols < 200)], axis=1)
    ctr = int(rows[np.argmax(prof)])
    if ctr == 15 and list(cols) == list(range(16, 336)):
        vis[k] = m
    del ramps
names = list(vis)
log(f'visits with the trace on row 15: {len(names)}: {names}')
rows = np.arange(8, 24)
cols = np.arange(16, 336)
rs = np.abs(rows - 15) <= 5


def usable(m):
    pk = m[:, rs].max(1)
    pk = np.maximum(np.maximum(pk, np.roll(pk, 1, 1)), np.roll(pk, -1, 1))
    return pk < 53e3


US = {k: usable(m) for k, m in vis.items()}


def fit(use_names, r_idx):
    """a, b, max charge and number of samples per column of one row."""
    out = np.zeros((len(cols), 4))
    for c in range(len(cols)):
        A_rows, y_rows = [], []
        vv = []
        for iv, k in enumerate(use_names):
            m = vis[k]
            g = np.nonzero(US[k][:, c])[0]
            if not len(g):
                continue
            x = m[g, r_idx, c]
            vv.append((iv, g, x))
        if len(vv) < 3:
            continue
        n = sum(len(v[1]) for v in vv)
        A = np.zeros((n, len(vv) + 2))
        y = np.zeros(n)
        i = 0
        for n_, (iv, g, x) in enumerate(vv):
            tt = g + 1. + TAU*(g == 0)
            u = x/SC
            A[i:i + len(g), n_] = tt
            A[i:i + len(g), -2] = SC*u**2
            A[i:i + len(g), -1] = SC*u**3
            y[i:i + len(g)] = L0(x)
            i += len(g)
        # ridge on the two curve terms
        P = np.zeros(A.shape[1])
        P[-2:] = (3./0.05)**2/SC**0
        co = np.linalg.solve(A.T @ A + np.diag(P*(SC/1e0)**0 + 1e-9), A.T @ y)
        xm = max(v[2].max() for v in vv)
        out[c] = (-co[-2], -co[-1], xm, n)
    return out


R15 = list(rows).index(15)
train = [k for k in names if k != 'wasp39']
half1, half2 = train[::2], train[1::2]
log(f'train {len(train)} visits; split {half1} / {half2}')
dep = lambda f, xq: SC*(f[:, 0]*(xq/SC)**2 + f[:, 1]*(xq/SC)**3)/xq*100
hp = lambda y, n=9: y - median_filter(y, n, mode='nearest')
SEL = (cols >= 89) & (cols < 121)
SEL2 = (cols >= 70) & (cols < 135)
for ri, lab in ((R15, 'row 15'), (R15 - 1, 'row 14'), (R15 + 1, 'row 16')):
    fa, fb = fit(half1, ri), fit(half2, ri)
    for xq in (2e4, 3e4, 4e4):
        da, db = hp(dep(fa, xq)), hp(dep(fb, xq))
        for s_, nm in ((SEL, '89-121'), (SEL2, '70-135')):
            log(f'  {lab}, departure at {xq/1e3:.0f} kDN, cols {nm}: two disjoint sets of stars, r {np.corrcoef(da[s_], db[s_])[0, 1]:+.2f}, sd {da[s_].std():.2f} {db[s_].std():.2f}%')
F = {ri: fit(train, ri) for ri in (R15 - 1, R15, R15 + 1)}
np.savez(OUT/'core_curves.npz', cols=cols, **{f'row{rows[ri]}': v for ri, v in F.items()})
Acol = np.zeros((16, 320))
Bcol = np.zeros((16, 320))
for ri, v in F.items():
    Acol[ri] = v[:, 0] - median_filter(v[:, 0], 15, mode='nearest')
    Bcol[ri] = v[:, 1] - median_filter(v[:, 1], 15, mode='nearest')
wide = np.load(C.WIDE_LD)
ok = np.isfinite(wide['centres']) & np.isfinite(wide['q1'])
fine = np.load(S.OUT)['fine']
orig = C.own_curve
mask15 = np.zeros((16, 320))
mask15[R15] = 1.
mask3 = np.zeros((16, 320))
mask3[R15 - 1:R15 + 2] = 1.
res = {}
for name, mk in (('shared curve', None), ('core pixel curves, row 15', mask15), ('core pixel curves, rows 14-16', mask3)):
    if mk is not None:
        AA, BB = Acol*mk, Bcol*mk
        C.own_curve = lambda *_, AA=AA, BB=BB, **__: (lambda x: L0(np.asarray(x, float)) + SC*(AA*(np.asarray(x, float)/SC)**2 + BB*(np.asarray(x, float)/SC)**3))
    r = C.run('wasp39', None, directory='runs/prism_multi/means', quiet=True)
    C.own_curve = orig
    orb = json.loads(str(r['orbit']))
    wl, reads, k = r['wl'], r['reads'], r['resp_a']/r['resp_b']
    use = np.nonzero((wl > 0.86) & (wl < 2.06) & np.isfinite(r['flux'][0]))[0]
    tr = np.array([S.truth_for_bins(np.array([wl[j] - 1e-3, wl[j] + 1e-3]), wl, np.eye(len(wl))[j], 2.0, fine)[0] for j in use])
    dd = np.array([C.fit_bin(r['flux'][:, j].astype(float), r['times'], orb, C.ORBITS['wasp39']['per'],
                             np.interp(wl[j], wide['centres'][ok], wide['q1'][ok]),
                             np.interp(wl[j], wide['centres'][ok], wide['q2'][ok]), 1)[:2] for j in use])
    W = wl[use]
    cub = lambda y: y - np.polyval(np.polyfit(W, y, 3), W)
    raw = cub(1e6*(dd[:, 0] - tr[:, 0]))
    wf = cub(1e6*(dd[:, 0]/k[use] - tr[:, 0]))
    err = 1e6*np.median(np.hypot(dd[:, 1], tr[:, 1]))
    kh = hp(k[use])
    res[name] = kh
    log(f'{name:32s}: no factor {raw.std():4.0f} ppm per column, with factor {wf.std():4.0f}, noise {err:3.0f}; factor pattern {1e2*kh.std():.2f}%; r with shared-curve pattern {np.corrcoef(kh, res["shared curve"])[0, 1]:+.2f}')
    row = []
    for n in (2, 3, 4, 5):
        m = reads[use] == n
        row.append(f'{n} groups ({m.sum()}): no factor {raw[m].std():3.0f}, with {wf[m].std():3.0f}, pattern {1e2*kh[m].std():.2f}%')
    log('    ' + ' | '.join(row))
    # 0.2-column binning: scatter in 5-column groups
    fm = np.median(r['flux'], axis=0)[use]
    five = [np.sum(fm[i:i + 5]*raw[i:i + 5])/fm[i:i + 5].sum() for i in range(len(raw) - 4)]
    log(f'    5 columns, no factor: {np.std(five):.0f} ppm')
(OUT/'core_curves.txt').write_text('\n'.join(lines) + '\n')
