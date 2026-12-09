"""At what level does migration start, and do faint pixel clusters help pin the response curve? All targets, all rows.

Data: whole-subarray block ramps, runs/prism_multi/full/full_* (six visits, blocks of 20) and
runs/prism_multi/frame/frame_* (the other targets, blocks of 200 or 40); blk - bgblk, rows 4-27, every column.
Per visit: the median over blocks (first ~80 s left out) of the levels X_k = R_k - R_1 + (R_2 - R_1), bad pixels
replaced along the row.

1. Box curve. 3-column boxes over rows 4-27 conserve the charge that migration moves (until a fill), so their
   linearised gains are flat. Curve per visit, and jointly over all visits.
2. Onset. With the joint box curve, every pixel's linearised gains dQ_k. Migration takes charge from the pixel that
   leads its neighbours (the column's peak row) and gives it to the wings; a level-only response leaves the gains
   flat. The change between consecutive gains, per kDN of level gained, s = (dQ_k - dQ_{k-1}) / dQ_{k-1} / dX,
   pooled over pixels in bins of the level at the boundary between the two gains, separately for the peak row and
   for 1, 2-3, >=4 rows from it. Zero for all classes below the onset; the peak row goes negative and the wings
   positive above it. Pixels are used while their column's peak is below LFILL.
3. Faint clusters. Curves from single pixels whose 3x3 neighbourhood stays below a level L (no pixel nearby leads
   by much, if L is below the onset), for a sweep of L; alone and jointly with the boxes.
  python prism_multi/frame_onset.py   (from validation/)
Output: runs/prism_multi/diff/frame_onset.txt, .npz; prism_multi/doc/box_conservation/frame_onset.png
"""
import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                        # noqa: E402
import numpy as np                                                     # noqa: E402

OUT = Path('runs/prism_multi/diff')
DOC = Path('prism_multi/doc/box_conservation')
SC, NC, LFILL, W = 6e4, 3, 38e3, 3
RW = np.arange(4, 28)
HOT = np.array([124, 125, 126, 129, 130, 131, 256, 257, 258])
GRID = np.array([1, 2, 5, 10, 20, 30])*1e3
LBINS = np.array([0.5, 1, 2, 3, 5, 7, 10, 14, 20, 27, 38])*1e3
CLASSES = [('peak row', lambda d: d == 0), ('1 row off', lambda d: d == 1),
           ('2-3 rows off', lambda d: (d >= 2) & (d <= 3)), ('>=4 rows off', lambda d: d >= 4)]
SKIP_S = 80.0                                                          # seconds left out at the start
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def Qrel(c, x):
    return sum(cn*(x/SC)**(n + 1) for n, cn in enumerate(c))


def visit_files():
    vs = {}
    for f in sorted(glob.glob('runs/prism_multi/full/full_*-seg*.npz')
                    + glob.glob('runs/prism_multi/frame/frame_*-seg*.npz')):
        if f.endswith('.part.npz'):
            continue
        name = re.sub(r'-seg\d+\.npz$', '', Path(f).name)
        v = re.sub(r'_\d{5}_\d{5}$', '', name.split('_', 1)[1])
        if Path(f).name.startswith('frame_'):
            v = v + ('_' + name.split('_')[-2] if v in ('ph2',) else '')
        vs.setdefault(v, []).append(f)
    return vs


def median_ramp(files):
    meds, nbs = [], []
    for i, f in enumerate(files):
        z = np.load(f)
        h = json.loads(str(z['header']))
        R = (z['blk'] - z['bgblk'][:, :, None])[:, :, RW]
        if i == 0:
            tint = float(h['TGROUP'])*(int(h['NGROUPS']) + 1)
            R = R[int(np.ceil(SKIP_S/(tint*int(z['block'])))):]
        meds.append(np.median(R, axis=0))
        nbs.append(len(R))
    return np.average(meds, axis=0, weights=nbs), h


def bad_fix(X):
    g = X[1] - X[0]
    nb = np.stack([np.roll(g, s, axis=1) for s in (-2, -1, 1, 2)])
    m = np.median(nb, axis=0)
    s = 1.4826*np.median(np.abs(nb - m), axis=0)
    bad = np.abs(g - m) > 8*np.maximum(s, 0.15*np.abs(m)) + 30
    bad[:, HOT] = False
    Xn = np.median(np.stack([np.roll(X, s_, axis=-1) for s_ in (-2, -1, 1, 2)]), axis=0)
    return np.where(bad[None], Xn, X), bad.sum()


def terms(X):
    return np.stack([X] + [X*(X/SC)**(n + 1) for n in range(NC)])     # (1+NC, ng, ...)


def segments(lo, hi):
    return [(lo, 123), (132, 255), (259, hi)]


def boxes(X, lo, hi):
    T = terms(X).sum(2)                                                # (1+NC, ng, 512)
    bl = [np.arange(c0, c0 + W) for a, b in segments(lo, hi) for c0 in range(a, b + 1 - W + 1, W)]
    S = np.stack([T[..., b].sum(-1) for b in bl], -1)
    mx = np.stack([X.max(1)[:, b].max(-1) for b in bl], -1)
    return S, mx


def prep(S, mx):
    dS = np.diff(S, axis=1)
    ok = np.cumprod(mx[1:] < LFILL, axis=0).astype(bool)
    keep = (ok.sum(0) >= 2) & (dS[0, 0] > 20)
    return dS[..., keep], ok[:, keep], keep


def normal(dS, ok):
    nk = ok.sum(0)
    F = (dS[0]*ok).sum(0)/nk
    dm = lambda a: np.where(ok, a - (a*ok).sum(0)/nk, 0)                   # noqa: E731
    w = np.sqrt(ok/F[None])
    A = (np.stack([dm(dS[1 + n]) for n in range(NC)], -1)*w[..., None]).reshape(-1, NC)
    y = (-dm(dS[0])*w).ravel()
    return A.T @ A, A.T @ y, (y @ y), len(y)


def solve(parts):
    AtA = sum(p[0] for p in parts)
    Atb = sum(p[1] for p in parts)
    yy = sum(p[2] for p in parts)
    n = sum(p[3] for p in parts)
    c = np.linalg.solve(AtA, Atb)
    chi = yy - 2*c @ Atb + c @ AtA @ c
    cov = np.linalg.inv(AtA)*chi/max(n - NC, 1)
    J = np.array([[(x/SC)**(k + 1) for k in range(NC)] for x in GRID])
    return c, np.sqrt(np.einsum('ij,jk,ik->i', J, cov, J))


def fmtc(c, e=None):
    if e is None:
        return ' '.join(f'{Qrel(c, x)*100:+6.2f}' for x in GRID)
    return ' '.join(f'{Qrel(c, x)*100:+6.2f}+-{ee*100:.2f}' for x, ee in zip(GRID, e))


# ---------- load
data = {}
for v, files in visit_files().items():
    R, h = median_ramp(files)
    X = R - R[:1] + (R[1] - R[0])
    X, nbad = bad_fix(X)
    colsum = (X[1] - X[0]).sum(0)
    lit = np.where(colsum > 300)[0]
    lo, hi = max(lit.min(), 16), min(lit.max(), 500)
    data[v] = dict(X=X, lo=lo, hi=hi, ng=X.shape[0], rate=(X[1] - X[0]).max(), nbad=nbad,
                   tgroup=float(h['TGROUP']), target=h['TARGPROP'])
order = sorted(data, key=lambda v: data[v]['rate'])
log(f'{len(data)} visits, rows {RW[0]}-{RW[-1]}, all columns; first {SKIP_S:.0f} s left out')

# ---------- 1. box curves
log('\n1. 3-column box curves, Q/X - 1 (%) at ' + ' '.join(f'{x/1e3:.0f}k' for x in GRID))
bparts = {}
for v in order:
    d = data[v]
    S, mx = boxes(d['X'], d['lo'], d['hi'])
    dS, ok, _ = prep(S, mx)
    bparts[v] = normal(dS, ok)
    c, e = solve([bparts[v]])
    log(f'  {v:22s} {d["ng"]:2d} groups, peak {d["rate"]:6.0f} DN/group, {dS.shape[-1]:3d} boxes: {fmtc(c, e)}')
CB, EB = solve(list(bparts.values()))
log(f'  joint, all visits: {fmtc(CB, EB)}')
log(f'  c = {np.array2string(CB, precision=5)}')

# ---------- 2. onset
log('\n2. Share of each pixel in its 3-column box, f_k = dQ_pix,k / dQ_box,k (common response and timing effects'
    ' cancel). Change between consecutive gains, (f_k - f_k-1)/f_k-1 per 10 kDN gained by the box peak (1e-4),'
    ' by the level of the box peak at the boundary (kDN)')
edges = LBINS
num = np.zeros((len(data), len(CLASSES), len(edges) - 1))
den = np.zeros_like(num)
npx = np.zeros_like(num)
for iv, v in enumerate(order):
    X = data[v]['X']
    lo, hi = data[v]['lo'], data[v]['hi']
    Q = X*(1 + Qrel(CB, X))
    dQ = np.diff(Q, axis=0)                                            # (ng-1, nr, 512)
    g = X[1] - X[0]
    pk = np.argmax(g, axis=0)
    dist = np.abs(np.arange(X.shape[1])[:, None] - pk[None])
    for a, b in segments(lo, hi):
        for c0 in range(a, b + 1 - W + 1, W):
            cc = np.arange(c0, c0 + W)
            dB = dQ[:, :, cc].sum((1, 2))                              # (ng-1,)
            bpk = X[:, :, cc].max((1, 2))                              # (ng,) box peak level
            if dB[0] < 20:
                continue
            f = dQ[:, :, cc]/dB[:, None, None]                         # (ng-1, nr, W)
            dd = dist[:, cc]
            gg = g[:, cc]
            for k in range(1, dQ.shape[0]):
                if bpk[k + 1] >= LFILL:
                    break
                step = 0.5*(bpk[k + 1] - bpk[k - 1])/1e4
                idx = np.digitize(bpk[k], edges) - 1
                if idx < 0 or idx >= len(edges) - 1:
                    continue
                for j, (_, fn) in enumerate(CLASSES):
                    m0 = fn(dd) & (gg > 20)
                    if not m0.any():
                        continue
                    # weight by the pixel's share: sum of changes of f over sum of f x step
                    num[iv, j, idx] += (f[k] - f[k - 1])[m0].sum()
                    den[iv, j, idx] += (f[k - 1][m0]).sum()*step
                    npx[iv, j, idx] += m0.sum()
s_all = num.sum(0)/np.maximum(den.sum(0), 1e-12)
log('  box peak (kDN):  ' + ' '.join(f'{a/1e3:>5.1f}-{b/1e3:<4.0f}' for a, b in zip(edges[:-1], edges[1:])))
for j, (name, _) in enumerate(CLASSES):
    log(f'  {name:13s} all ' + ' '.join(f'{x*1e4:+10.1f}' if n > 30 else f'{".":>10s}'
                                       for x, n in zip(s_all[j], npx.sum(0)[j])))
log('  per visit, peak row / 1 row off:')
for iv, v in enumerate(order):
    s = num[iv]/np.maximum(den[iv], 1e-12)
    log(f'  {v:22s} ' + ' '.join(f'{x*1e4:+10.1f}' if n > 10 else f'{".":>10s}' for x, n in zip(s[0], npx[iv, 0])))
    log(f'  {"":22s} ' + ' '.join(f'{x*1e4:+10.1f}' if n > 10 else f'{".":>10s}' for x, n in zip(s[1], npx[iv, 1])))

# ---------- 3. faint clusters
log('\n3. Curves from single pixels of 3-column regions whose peak (all rows, +-1 column) stays below L at the end'
    ' of the gain, Q/X - 1 (%)')
LS = [3e3, 5e3, 10e3, 15e3, 20e3, 30e3]
res3 = {}
for L in LS:
    pp = []
    npix = 0
    for v in order:
        X = data[v]['X']
        lo, hi = data[v]['lo'], data[v]['hi']
        cpk = X.max(1)                                                 # (ng, 512) column peak
        reg = np.maximum(np.maximum(np.roll(cpk, 1, 1), np.roll(cpk, -1, 1)), cpk)
        g = X[1] - X[0]
        sel = np.zeros(g.shape, bool)
        sel[:, lo:hi + 1] = True
        for a in (-1, 0, 1):
            sel[:, np.clip(HOT + a, 0, 511)] = False
        sel &= g > 20
        T = terms(X)[..., sel]
        mxp = np.broadcast_to(reg[:, None], X.shape)[:, sel]
        dS = np.diff(T, axis=1)
        ok = np.cumprod(mxp[1:] < L, axis=0).astype(bool)
        keep = ok.sum(0) >= 2
        if keep.sum() < 5:
            continue
        pp.append(normal(dS[..., keep], ok[:, keep]))
        npix += keep.sum()
    c, e = solve(pp)
    cj, ej = solve(pp + list(bparts.values()))
    res3[L] = (c, e, cj, ej)
    log(f'  L {L/1e3:4.0f}k, {npix:6d} pixels: alone {fmtc(c, e)}')
    log(f'  {"":20s} with boxes {fmtc(cj, ej)}')
log(f'  boxes alone                {fmtc(CB, EB)}')

np.savez(OUT/'frame_onset.npz', c_box=CB, e_box=EB, edges=edges, num=num, den=den, npx=npx,
         visits=np.array(order), classes=np.array([c[0] for c in CLASSES]))
(OUT/'frame_onset.txt').write_text('\n'.join(lines) + '\n')

# ---------- figure
cols = ['#0072B2', '#E69F00', '#009E73', '#CC79A7']
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
mid = np.sqrt(edges[:-1]*edges[1:])/1e3
for j, (name, _) in enumerate(CLASSES):
    m = npx.sum(0)[j] > 30
    ax[0].plot(mid[m], s_all[j][m]*1e4, 'o-', color=cols[j], label=name)
ax[0].axhline(0, color='0.6', lw=0.6)
ax[0].set_xscale('log')
ax[0].set_xlabel('box peak level at the boundary between gains (kDN)')
ax[0].set_ylabel('change of share in box per 10 kDN (1e-4)')
ax[0].set_title('all visits pooled', loc='left', fontsize=9)
ax[0].legend(frameon=False, fontsize=8)
cm = plt.get_cmap('viridis')
for iv, v in enumerate(order):
    s = num[iv, 0]/np.maximum(den[iv, 0], 1e-12)
    m = npx[iv, 0] > 10
    ax[1].plot(mid[m], s[m]*1e4, 'o-', ms=3, lw=0.8, color=cm(iv/max(len(order) - 1, 1)), label=v)
ax[1].axhline(0, color='0.6', lw=0.6)
ax[1].set_xscale('log')
ax[1].set_xlabel('box peak level at the boundary between gains (kDN)')
ax[1].set_title('peak row, per visit (faint to bright)', loc='left', fontsize=9)
ax[1].legend(frameon=False, fontsize=6, ncol=2)
fig.savefig(DOC/'frame_onset.png', dpi=140)
