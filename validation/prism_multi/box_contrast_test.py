"""Is charge conserved inside a full-height box? Box curves at the same level but different contrast.

If the charge pushed out of a column's peak row is all collected by its neighbours, a box enclosing them gives
the response curve G whatever the shape of the trace there. If some is lost in proportion to the contrast with
the neighbours, boxes on sharply peaked columns lose more and give a steeper curve than boxes on broad columns.
PRISM's trace is sharper at some wavelengths than at others, and the targets fill those columns to similar levels.
Sharpness of a 3-column box: the share of its brightest row in the box's first gain. Boxes of all 23 exposures,
split into terciles of sharpness, one curve per tercile fitted jointly over exposures. Box sums are fitted by
generalised least squares: group differences with V = F/g + 2 s^2 N and Cov[k, k+1] = -s^2 N (N pixels in the
box; gdiff_noise.py: g ~ 1, s ~ 7 DN); the box's light is profiled out.
Also: the same split inside each half of the spectrum (blue / red columns), so that sharpness is not only
standing in for wavelength.
  python prism_multi/box_contrast_test.py   (from validation/)
Output: runs/prism_multi/diff/box_contrast_test.txt
"""
import glob
import json
import re
from pathlib import Path

import numpy as np

OUT = Path('runs/prism_multi/diff')
import os
SC, NC, LFILL = 6e4, 3, 38e3
W = int(os.environ.get('BCT_W', '3'))
RW = np.arange(4, 28)
HOT = np.array([124, 125, 126, 129, 130, 131, 256, 257, 258])
GRID = np.array([2, 5, 10, 20, 30])*1e3
SKIP_S = 80.0
GAIN, RN = 1.0, 7.0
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
        if Path(f).name.startswith('frame_') and v == 'ph2':
            v = v + '_' + name.split('_')[-2]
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
    return np.average(meds, axis=0, weights=nbs)


def bad_fix(X):
    g = X[1] - X[0]
    nb = np.stack([np.roll(g, s, axis=1) for s in (-2, -1, 1, 2)])
    m = np.median(nb, axis=0)
    s = 1.4826*np.median(np.abs(nb - m), axis=0)
    bad = np.abs(g - m) > 8*np.maximum(s, 0.15*np.abs(m)) + 30
    bad[:, HOT] = False
    Xn = np.median(np.stack([np.roll(X, s_, axis=-1) for s_ in (-2, -1, 1, 2)]), axis=0)
    return np.where(bad[None], Xn, X)


def boxes(X, lo, hi):
    """Per box: terms (1+NC, ng), peak level per read (ng), sharpness, centre column."""
    T = np.stack([X] + [X*(X/SC)**(n + 1) for n in range(NC)])        # (1+NC, ng, nr, nc)
    g = X[1] - X[0]
    out = []
    for a, b in [(lo, 123), (132, 255), (259, hi)]:
        for c0 in range(a, b + 1 - W + 1, W):
            cc = np.arange(c0, c0 + W)
            gr = g[:, cc].sum(1)
            if gr.sum() < 20:
                continue
            out.append((T[..., cc].sum((-1, -2)), X[:, :, cc].max((1, 2)), gr.max()/gr.sum(), c0 + 1))
    return out


def gls_parts(bx):
    """Whitened, light-profiled rows of one set of boxes: y (ng-1 per box), A (.., NC)."""
    ys, As = [], []
    for S, mx, _, _ in bx:
        dS = np.diff(S, axis=1)                                        # (1+NC, ng-1)
        n = int(np.cumprod(mx[1:] < LFILL).sum())
        if n < 2:
            continue
        lam = max(dS[0, 0], 0)/GAIN
        npx = W*len(RW)
        Sg = np.diag(np.full(n, lam + 2*RN**2*npx)) - RN**2*npx*(np.eye(n, k=1) + np.eye(n, k=-1))
        L = np.linalg.cholesky(Sg)
        V = np.linalg.solve(L, np.concatenate([dS[0, :n, None], -dS[1:, :n].T], 1))
        o = np.linalg.solve(L, np.ones(n))
        V = V - np.outer(o, o @ V)/(o @ o)
        ys.append(V[:, 0])
        As.append(V[:, 1:])
    return np.concatenate(ys), np.concatenate(As)


def solve(y, A):
    c = np.linalg.lstsq(A, y, rcond=None)[0]
    r = y - A @ c
    cov = np.linalg.inv(A.T @ A)*(r @ r)/(len(y) - NC)
    J = np.array([[(x/SC)**(n + 1) for n in range(NC)] for x in GRID])
    return c, np.sqrt(np.einsum('ij,jk,ik->i', J, cov, J))


def fmtc(c, e):
    return ' '.join(f'{Qrel(c, x)*100:+6.2f}+-{ee*100:.2f}' for x, ee in zip(GRID, e))


allb = []
for v, files in visit_files().items():
    X = bad_fix((lambda R: R - R[:1] + (R[1] - R[0]))(median_ramp(files)))
    colsum = (X[1] - X[0]).sum(0)
    lit = np.where(colsum > 300)[0]
    for b in boxes(X, max(lit.min(), 16), min(lit.max(), 500)):
        allb.append((v,) + b)
    print(v, len(allb), flush=True)
sh = np.array([b[3] for b in allb])
col = np.array([b[4] for b in allb])
pk = np.array([b[2][-1] for b in allb])
log(f'{len(allb)} boxes (3 columns x rows 4-27) in 23 exposures; sharpness = brightest row share of the box')
log('Q/X - 1 (%) at ' + ' '.join(f'{x/1e3:.0f}k' for x in GRID))
q = np.percentile(sh, [100/3, 200/3])
log(f'sharpness terciles: < {q[0]:.3f} | {q[0]:.3f}-{q[1]:.3f} | > {q[1]:.3f}')


def run(mask, label):
    bx = [allb[i][1:] for i in np.where(mask)[0]]
    y, A = gls_parts(bx)
    c, e = solve(y, A)
    reach = np.percentile(pk[mask], 90)
    log(f'  {label:34s} {mask.sum():5d} boxes, 90% peak below {reach/1e3:4.1f}k: {fmtc(c, e)}')
    return c, e


run(np.ones(len(allb), bool), 'all')
for half, hm in (('all columns', np.ones(len(allb), bool)), ('blue half (col < 250)', col < 250),
                 ('red half (col >= 250)', col >= 250)):
    log(f' {half}:')
    qq = np.percentile(sh[hm], [100/3, 200/3])
    for lab, m in ((f'broad   (share < {qq[0]:.3f})', sh < qq[0]), (f'middle', (sh >= qq[0]) & (sh < qq[1])),
                   (f'sharp   (share > {qq[1]:.3f})', sh >= qq[1])):
        run(hm & m, lab)
(OUT/f'box_contrast_test_W{W}.txt').write_text('\n'.join(lines) + '\n')
