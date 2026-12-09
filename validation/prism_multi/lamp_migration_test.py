"""Does charge move between pixels in the lamp flats?

Uniform light, but the flat (quantum efficiency, area) differs from pixel to pixel by ~3%, so a pixel
that collects more than its neighbours fills faster and builds up contrast. With one G and no exchange
of charge, its rate slows only through the curvature of G: rate_k/rate_0 - neighbours' = (N G''/G') delta
at charge N, delta = the pixel's early rate over its neighbours' - 1. Charge sharing adds a further
loss (more negative coefficient), from vertical and sideways neighbours separately.
For windows of groups at increasing charge: regress the pixel's relative slow-down (its rate in the window
over its early rate, divided by the same for its neighbours) on delta_y (over the pixels above and below)
and delta_x (left and right), together; compare with the curvature of the lamp G.
  python prism_multi/lamp_migration_test.py   (from validation/)
Output: runs/prism_multi/pixel/lamp_migration_test.txt
"""
from pathlib import Path

import numpy as np

np.seterr(divide='ignore', invalid='ignore')
lm = np.load('runs/prism_multi/brainstorm/lamp_meds.npz')
zg = np.load('runs/prism_multi/pixel/lamp_G.npz')
grid, Gg = zg['grid'], zg['G']
d1 = np.gradient(Gg, grid)
d2 = np.gradient(d1, grid)
R = np.arange(10, 20)
CSETS = (('columns 130-190 (reach ~45 kDN)', np.arange(130, 191)), ('columns 191-330', np.arange(191, 331)))
WIN = [(10, 20), (25, 35), (40, 50), (55, 65), (70, 80), (85, 95), (100, 110)]
lines = ['lamp flats: relative slow-down of a pixel vs its early excess over its neighbours (FLAT5 medians)',
         'per window: median charge; coefficients on delta_y and delta_x (+- error); expected from the curvature of G alone N G\'\'/G\' ;',
         'the excess of the delta_y coefficient over delta_x (sharing along the column minus sideways)']
RATE = {}
for e in ('2024', '2025', '2026'):
    d = lm[e].astype(float)
    RATE[e] = d - np.median(d[:, 0:5], axis=1, keepdims=True)


def excess(r0):
    up, dn, lf, rt = (np.roll(r0, s, a) for s, a in ((1, 0), (-1, 0), (1, 1), (-1, 1)))
    return r0/(0.5*(up + dn)) - 1, r0/(0.5*(lf + rt)) - 1


lines.append('delta (the flat) from the OTHER two epochs, groups 2-10, so its noise is independent of the slow-down')
for e in RATE:
    d = RATE[e]
    oth = [o for o in RATE if o != e]
    dy, dx = excess(np.mean([(RATE[o][9] - RATE[o][1])/8. for o in oth], 0))
    r0 = (d[9] - d[1])/8.
    for lab, C in CSETS:
        lines.append(f'{e}, {lab}:')
        for g0, g1 in WIN:
            rk = (d[g1 - 1] - d[g0 - 1])/(g1 - g0)
            q = rk/r0
            qn = 0.25*sum(np.roll(q, s, a) for s, a in ((1, 0), (-1, 0), (1, 1), (-1, 1)))
            y = q/qn - 1
            Nm = 0.5*(d[g0 - 1] + d[g1 - 1])
            sel = np.zeros_like(r0, bool)
            sel[np.ix_(R, C)] = True
            sel &= (np.abs(dy) < 0.1) & (np.abs(dx) < 0.1) & np.isfinite(y) & (np.abs(y) < 0.1)
            A = np.stack([np.ones(sel.sum()), dy[sel], dx[sel]], 1)
            c, *_ = np.linalg.lstsq(A, y[sel], rcond=None)
            res = y[sel] - A @ c
            sg = 1.4826*np.median(np.abs(res))
            err = sg*np.sqrt(np.diag(np.linalg.inv(A.T @ A)))
            N = np.median(Nm[sel])
            expc = np.interp(N, grid, grid*d2/d1)
            lines.append(f'  groups {g0:3d}-{g1:3d}, N ~ {N/1e3:5.1f} kDN ({sel.sum()} px): delta_y {c[1]:+.3f} +- {err[1]:.3f}, '
                         f'delta_x {c[2]:+.3f} +- {err[2]:.3f}; G curvature alone {expc:+.3f}; y - x {c[1] - c[2]:+.3f}')
txt = '\n'.join(lines)
print(txt)
Path('runs/prism_multi/pixel/lamp_migration_test.txt').write_text(txt + '\n')
