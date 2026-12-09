"""What the per-pixel response scales of joint_shared_law.py picked up: they are a row pattern (rows 13-14 and 17
below the common curve, 15-16 above, the same in every column), not pixel-to-pixel scatter. Two readings:
  a. a response that differs by detector row (fixed to the detector);
  b. a flow the symmetric wells miss, e.g. one that prefers one direction along the columns (up vs down), which on
     a trace centred near rows 14-15 looks like rows trading charge at high level.
Tested on the same data and held-out split, each added to R0 (poly curve + row wells m1-3) and R2 (+ coupling):
  per-row scale      the curve scaled by (1 + d_r) per row r (18 free values; curve held at the base fit's shape)
  one-way coupling   pixel p hands g(u_p) F_p to the pixel one row up only (conserving), m 1-3
  one-way wells      the row-edge move gets a part that does not flip with the edge direction:
                     s = H(u_q) - H(u_p) + J(u_q) + J(u_p)   (charge moves up at every edge, more when fuller), m 1-3
  python prism_multi/joint_row_structure.py   (from validation/)
Output: runs/prism_multi/diff/joint_row_structure.txt
"""
from pathlib import Path

import numpy as np

import depletion_model as DM
import flow_law as FL
import joint_depletion as JD
import joint_shared_law as SL

OUT = Path('runs/prism_multi/diff')
SC = 6e4
ROWS = np.arange(3, 21)                                               # fitted rows of the 4-27 array (rows 7-24)
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def design(P, c_curve):
    X, F = P['X'], P['F']
    dX = np.diff(X, axis=0)
    u = X/SC
    cur = [-np.diff(X*u**n, axis=0) for n in (1, 2, 3)]
    W = DM.depletion_terms(X, F, 3, 'edge')
    I = DM.ipc_terms(X, F, 2)
    um = 0.5*(X[1:] + X[:-1])/SC
    # per-row curve scale columns (curve shape fixed)
    gcur = sum(c*cc for c, cc in zip(c_curve, cur))
    rowcols = []
    for r in ROWS:
        z = np.zeros_like(gcur)
        z[:, r] = gcur[:, r]
        rowcols.append(z)
    # one-way coupling: p gives g_p to p-1 (one row up in array index): p receives g from p+1, loses its own
    one = []
    for m in (1, 2, 3):
        g = um**m*F[None]
        one.append(FL.shift(g, 1, 0) - g)
    # one-way wells: p's + edge (with q = p+1) moves into q by J(u_p) + J(u_q): p gains Ie (J_p + J_q) from q
    Ip = DM.edge_light(F, -2)[None]
    oww = []
    for m in (1, 2, 3):
        s = um**m + FL.shift(um**m, 1, 0)                             # move of p's + edge into q
        f = Ip*s                                                       # light moved from q to p across + edge
        oww.append(f - FL.shift(f, -1, 0))
    cols = cur + [W[('rows', m)] for m in (1, 2, 3)] + [I[(a, m)] for a in ('rows', 'cols') for m in (1, 2)] \
        + rowcols + one + oww
    D = JD.whiten(P, dX, cols)
    B = np.column_stack([D['y'], D['A']])
    return dict(G=B.T @ B, n=len(D['y']))


def main():
    vf = FL.visit_files()
    vis = sorted(vf)
    z = np.load(OUT/'joint_shared_law.npz')
    base = z[f'th_{list(z["th_names"]).index("R0 poly curve + row wells m1-3")}']
    c_curve = base[SL.C_CUR[:3]]
    data = {}
    for v in vis:
        data[v] = design(JD.prepare(v, vf), c_curve)
        print(v, data[v]['n'], flush=True)
    Gall, nall = SL.gsum([data[v] for v in vis])
    Gtr, _ = SL.gsum([data[v] for v in vis if not v.startswith(JD.HELD)])
    Gte, nte = SL.gsum([data[v] for v in vis if v.startswith(JD.HELD)])
    NP = Gall.shape[0] - 1
    CUR, WR, IPC = [0, 1, 2], [3, 4, 5], [6, 7, 8, 9]
    RS = list(range(10, 10 + len(ROWS)))
    ONE = list(range(RS[-1] + 1, RS[-1] + 4))
    OWW = list(range(ONE[-1] + 1, ONE[-1] + 4))
    o = np.zeros(NP)
    log(f'{"model":44s} {"npar":>4s} {"chi2/n":>8s} {"held-out":>9s}   curve % 5/10/20/30 kDN')
    res = {}
    for bname, bcols in (('R0', CUR + WR), ('R2', CUR + WR + IPC)):
        for name, extra in (('', []), (' + per-row scale', RS), (' + one-way coupling', ONE),
                            (' + one-way wells', OWW), (' + one-way wells + one-way coupling', OWW + ONE),
                            (' + one-way wells + per-row scale', OWW + RS)):
            T = SL.T_of(NP, bcols + extra)
            q, c2 = SL.fitG(Gall, T, o)
            qt, _ = SL.fitG(Gtr, T, o)
            th, tht = T @ q, T @ qt
            log(f'{bname + name:44s} {T.shape[1]:4d} {c2/nall:8.5f} {SL.chiG(Gte, nte, tht):9.5f}   '
                + ' '.join(f'{SL.curve(th[CUR], x)*100:+5.2f}' for x in SL.GRID))
            res[bname + name] = th
            if RS[0] in bcols + extra:
                log('      per-row scale d_r: ' + ' '.join(f'{r + 4}:{th[i]:+.2f}' for r, i in zip(ROWS, RS)))
            if OWW[0] in bcols + extra:
                log('      one-way edge move J (px, up) at 5/10/20/30/38 kDN: '
                    + ' '.join(f'{SL.hpoly(th[OWW], x):+.4f}' for x in SL.UU)
                    + ';  H_rows ' + ' '.join(f'{SL.hpoly(th[WR], x):+.4f}' for x in SL.UU))
            if ONE[0] in bcols + extra:
                log('      one-way coupling, % of own signal to the row above: '
                    + ' '.join(f'{SL.hpoly(th[ONE], x)*100:+.3f}' for x in SL.UU))
    (OUT/'joint_row_structure.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
