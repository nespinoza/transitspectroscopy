"""The star-only response curve across all reduced PRISM visits, and single pixels in faint targets.

Data: runs/prism_multi/ramps_<visit>-segNNN.npz (prism_reduce_ramps.py: raw - superbias - background rows,
rows 8-23 x columns 16-335, block medians of 20 integrations), 3 to 33 groups. Per visit: the median ramp
(first 3 blocks left out), bad pixels replaced along the row, levels X_k = R_k - R_1 + (R_2 - R_1).
For each visit:
  A. the curve from box_transit_test.py (fitted on TRAPPIST-1 x5 + WASP-39, 3-column boxes) applied to its
     3-column boxes (rows 8-23): mean fractional slope per group of the linearised gains, by peak level;
  B. a curve fitted on that visit's 3-column boxes alone (where its levels reach);
  C. a curve fitted on that visit's single pixels (all lit pixels), and the box curve's residual slope on single
     pixels by distance from the column's peak row.
Then one joint box fit over all visits.
Gains are used while every pixel of the box (or the pixel) is below LFILL at the end of the gain.
  python prism_multi/box_all_targets.py   (from validation/)
Output: runs/prism_multi/diff/box_all_targets.txt
"""
import glob
import re
from pathlib import Path

import numpy as np

OUT = Path('runs/prism_multi/diff')
SC, NC, LFILL, W, SKIP = 6e4, 3, 38e3, 3, 3
C6 = np.load(OUT/'box_transit_test.npz')['c']
HOT = np.array([124, 125, 126, 129, 130, 131, 256, 257, 258]) - 16
GRID = np.array([1, 2, 5, 10, 20, 30])*1e3
BINS = [0, 2e3, 5e3, 15e3, LFILL]
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def Qrel(c, x):
    return sum(cn*(x/SC)**(n + 1) for n, cn in enumerate(c))


def bad_fix(X):
    g = X[1] - X[0]
    nb = np.stack([np.roll(g, s, axis=1) for s in (-2, -1, 1, 2)])
    m = np.median(nb, axis=0)
    s = 1.4826*np.median(np.abs(nb - m), axis=0)
    bad = np.abs(g - m) > 8*np.maximum(s, 0.15*np.abs(m)) + 30
    bad[:, HOT] = False
    Xn = np.median(np.stack([np.roll(X, s_, axis=-1) for s_ in (-2, -1, 1, 2)]), axis=0)
    return np.where(bad[None], Xn, X), bad.sum()


def terms_boxes(X, lo, hi):
    T = np.stack([X] + [X*(X/SC)**(n + 1) for n in range(NC)]).sum(2)      # (1+NC, ng, 320)
    segs = [(lo, 123 - 16), (132 - 16, 255 - 16), (259 - 16, hi)]
    bl = [np.arange(c0, c0 + W) for a, b in segs for c0 in range(a, b + 1 - W + 1, W)]
    S = np.stack([T[..., b].sum(-1) for b in bl], -1)
    mx = np.stack([X.max(1)[:, b].max(-1) for b in bl], -1)
    return S, mx


def terms_pixels(X, lo, hi):
    g = X[1] - X[0]
    sel = np.zeros(g.shape, bool)
    sel[:, lo:hi + 1] = True
    sel[:, HOT] = False
    sel &= g > 20
    sel[0] = sel[-1] = False
    T = np.stack([X] + [X*(X/SC)**(n + 1) for n in range(NC)])
    pk = np.argmax(g, axis=0)
    dist = np.abs(np.arange(X.shape[1])[:, None] - pk[None])
    return T[..., sel], X[:, sel], dist[sel]


def prep(S, mx):
    dS = np.diff(S, axis=1)
    ok = np.cumprod(mx[1:] < LFILL, axis=0).astype(bool)
    keep = (ok.sum(0) >= 2) & (dS[0, 0] > 20)
    return dS[..., keep], ok[:, keep], mx[-1, keep]


def normal(dS, ok):
    nk = ok.sum(0)
    F = (dS[0]*ok).sum(0)/nk
    dm = lambda a: np.where(ok, a - (a*ok).sum(0)/nk, 0)                   # noqa: E731
    w = np.sqrt(ok/F[None])
    A = (np.stack([dm(dS[1 + n]) for n in range(NC)], -1)*w[..., None]).reshape(-1, NC)
    y = (-dm(dS[0])*w).ravel()
    return A.T @ A, A.T @ y, A, y


def fit(dS, ok):
    AtA, Atb, A, y = normal(dS, ok)
    p = np.linalg.solve(AtA, Atb)
    r = y - A @ p
    cov = np.linalg.inv(AtA)*(r @ r)/max(len(y) - NC, 1)
    J = np.array([[(x/SC)**(n + 1) for n in range(NC)] for x in GRID])
    return p, np.sqrt(np.einsum('ij,jk,ik->i', J, cov, J))


def slope(dS, ok, c):
    dQ = dS[0] + sum(c[n]*dS[1 + n] for n in range(NC))
    nk = ok.sum(0)
    F = (dQ*ok).sum(0)/nk
    k = np.arange(dS.shape[1])[:, None]
    kk = (k*ok).sum(0)/nk
    return (np.where(ok, (k - kk)*(dQ - F), 0)).sum(0)/(np.where(ok, (k - kk)**2, 0)).sum(0)/F, F


def binned(sl, F, mx):
    out = []
    for a, b in zip(BINS[:-1], BINS[1:]):
        m = (mx >= a) & (mx < b) & np.isfinite(sl)
        out.append((np.average(sl[m], weights=F[m]), np.std(sl[m])/np.sqrt(m.sum()), m.sum()) if m.sum() > 3 else None)
    return out


def fmt(b):
    return '  '.join(f'{x[0]*1e4:+6.1f}+-{x[1]*1e4:4.1f}' if x else f'{".":>12s}' for x in b)


visits = sorted({re.sub(r'-seg\d+\.npz$', '', Path(f).name)[6:] for f in glob.glob('runs/prism_multi/ramps_*-seg*.npz')})
log(f'curve of the six-visit fit (box_transit_test): Q/X - 1 at {GRID/1e3} kDN: '
    + ' '.join(f'{Qrel(C6, x)*100:+.2f}%' for x in GRID))
log('A: six-visit curve on each visit\'s 3-column boxes, mean slope per group (1e-4) in boxes peaking '
    + ' / '.join(f'{a/1e3:.0f}-{b/1e3:.0f}k' for a, b in zip(BINS[:-1], BINS[1:])) + ' (raw = no linearisation)')
store, AtA_all, Atb_all = {}, np.zeros((NC, NC)), np.zeros(NC)
for v in visits:
    files = sorted(glob.glob(f'runs/prism_multi/ramps_{v}-seg*.npz'))
    meds, nbs = [], []
    for i, f in enumerate(files):
        R = np.load(f)['ramps']
        if i == 0:
            R = R[SKIP:]
        meds.append(np.median(R, axis=0))
        nbs.append(len(R))
    R = np.average(meds, axis=0, weights=nbs)
    ng = R.shape[0]
    X = R - R[:1] + (R[1] - R[0])
    X, nbad = bad_fix(X)
    colsum = (X[1] - X[0]).sum(0)
    lit = np.where(colsum > 200)[0]
    lo, hi = max(lit.min(), 1), min(lit.max(), 318)
    S, mx = terms_boxes(X, lo, hi)
    dS, ok, pk = prep(S, mx)
    rate = (X[1] - X[0]).max()
    log(f'\n{v}: {ng} groups, peak rate {rate:.0f} DN/group, peak level at last read {X[-1].max():.0f} DN, '
        f'{dS.shape[-1]} boxes, {nbad} bad pixels')
    log('  A six-visit curve: ' + fmt(binned(*slope(dS, ok, C6), pk)))
    log('    raw            : ' + fmt(binned(*slope(dS, ok, np.zeros(NC)), pk)))
    AtA, Atb, *_ = normal(dS, ok)
    AtA_all += AtA
    Atb_all += Atb
    pB, eB = fit(dS, ok)
    reach = np.percentile(pk, 98)
    log(f'  B own boxes (98% of boxes peak below {reach/1e3:.1f} kDN): '
        + ' '.join(f'{Qrel(pB, x)*100:+.2f}+-{e*100:.2f}' for x, e in zip(GRID, eB)))
    Tp, Xp, dist = terms_pixels(X, lo, hi)
    dSp, okp, pkp = prep(Tp, Xp)
    pP, eP = fit(dSp, okp)
    log('  C own pixels: ' + ' '.join(f'{Qrel(pP, x)*100:+.2f}+-{e*100:.2f}' for x, e in zip(GRID, eP)))
    distk = dist[(np.cumprod(Xp[1:] < LFILL, 0).astype(bool).sum(0) >= 2) & (np.diff(Tp, axis=1)[0, 0] > 20)]
    slp, Fp = slope(dSp, okp, C6)
    log('    six-visit curve on single pixels, median slope (1e-4) by rows from the column peak 0 / 1 / 2-3 / >=4: '
        + ' / '.join(f'{np.median(slp[m])*1e4:+.1f} (n {m.sum()})' if m.sum() > 5 else '.'
                     for m in (distk == 0, distk == 1, (distk >= 2) & (distk <= 3), distk >= 4)))
    store[v] = (dS, ok, pk)

p = np.linalg.solve(AtA_all, Atb_all)
log(f'\njoint box fit, all {len(visits)} visits (rows 8-23): ' + ' '.join(f'{Qrel(p, x)*100:+.2f}%' for x in GRID))
log('six-visit curve (rows 4-27):            ' + ' '.join(f'{Qrel(C6, x)*100:+.2f}%' for x in GRID))
(OUT/'box_all_targets.txt').write_text('\n'.join(lines) + '\n')
