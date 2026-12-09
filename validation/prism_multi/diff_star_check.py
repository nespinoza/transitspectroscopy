"""Do the lamp curves fitted on group differences make the stars' gains flat?

For each visit (out-of-transit block means, rows 11-19, pixels of columns whose peak stays below 30 kDN), the
reads are linearised with each curve and, where fitted, divided by the lamp's time term (1 + g_k), which is
common to all pixels at a given group. The column-sum gains of groups 2-5 are then compared with their mean:
a correct curve leaves them flat at every brightness. Old: the lamp curve fitted on cumulative medians.
  python prism_multi/diff_star_check.py   (from validation/)
Output: runs/prism_multi/diff/star_check.txt
"""
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, 'prism_multi')
D, OUT = Path('runs/prism_multi/full'), Path('runs/prism_multi/diff')
VIS = ['trappist1_1331o001', 'trappist1_1331o002', 'trappist1_1331o003', 'trappist1_1331o104',
       'trappist1_9256o013', 'wasp39']
TR = np.arange(11, 20)
HOT = [124, 125, 126, 129, 130, 131, 256, 257, 258]
SC = 6e4
E_OLD = np.load('runs/prism_multi/brainstorm/lamp_own_curve.npy')
z = np.load(OUT/'lamp_curve_diff.npz')
GB, NC = list(z['gb']), int(z['nc'])
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def G(a, N):
    v = N/SC
    return N*(1 + sum(c*v**(n + 1) for n, c in enumerate(a)))


def dG(a, N):
    v = N/SC
    return 1 + sum(c*(n + 2)*v**(n + 1) for n, c in enumerate(a))


def Qinv(a, X):
    N = np.array(X, float)
    for _ in range(30):
        N = N - (G(a, N) - X)/dG(a, N)
    return N


def gvec(g, nk):
    out = np.zeros(nk)
    for j in range(len(GB) - 2):
        out[GB[j]:GB[j + 1]] = g[j]
    return out


VARS = [('old lamp curve', lambda X: X*(1 + sum(c*(X/SC)**(n + 1) for n, c in enumerate(E_OLD))), None)]
for key, name in (('A', 'diff, int 1, no time term'), ('B', 'diff, int 1, + time term'),
                  ('C', 'diff, ints 2-10, + time term'), ('D', 'diff, ints 2-10, no time term')):
    p = z[key]
    a, g = p[:NC], (p[NC:] if len(p) > NC else None)
    VARS.append((name, (lambda a_: (lambda X: Qinv(a_, X)))(a), None if g is None else gvec(g, 109)[1:5]))
log('Column-sum gains of groups 2-5 (rows 11-19), linearised (and divided by 1 + g_k where a time term was fitted), '
    'relative to their mean, 1e-4; columns binned by the brightest pixel at group 5')
BINS = [(1e3, 4e3), (4e3, 8e3), (8e3, 14e3), (14e3, 20e3), (20e3, 30e3)]
summary = {}
for LAB in VIS:
    zz = np.load(D/f'reset_rows_{LAB}.npz')
    oot = (zz['p'] == 0) & zz['goodb']
    acc, n, i0 = 0, 0, 0
    for f in sorted(glob.glob(str(D/f'full_{LAB}_*-seg*.npz'))):
        q = np.load(f)
        m = oot[i0:i0 + len(q['blk'])]
        i0 += len(m)
        acc = acc + (q['blk'][m] - q['bgblk'][m][:, :, None, :]).sum(0, dtype=float)
        n += m.sum()
    X = (acc/n)[:, TR]                                           # (5, 9, 512)
    pk = X[4].max(0)
    ok = np.ones(512, bool)
    ok[HOT] = False
    log(f'\n{LAB}')
    log(f'  {"":32s}' + ''.join(f'  peak {lo/1e3:2.0f}-{hi/1e3:2.0f} kDN: g3 g4 g5 ' for lo, hi in BINS))
    for name, lin, gk in VARS:
        Q = lin(X)
        dQ = np.diff(Q, axis=0).sum(1)                           # gains 2..5, column sums (4, 512)
        if gk is not None:
            dQ = dQ/(1 + gk[:, None])
        rel = dQ/dQ.mean(0) - 1
        row = f'  {name:32s}'
        for lo, hi in BINS:
            s = ok & (pk >= lo) & (pk < hi)
            r = np.median(rel[:, s] - rel[0:1, s], axis=1)*1e4
            row += f'  ({s.sum():3d})  {r[1]:+4.0f} {r[2]:+4.0f} {r[3]:+4.0f} '
            summary.setdefault(name, []).append(r[3])
        log(row)
log('\nGain 5 minus gain 2 (1e-4), mean over the six visits, per brightness bin ' +
    ' '.join(f'{lo/1e3:.0f}-{hi/1e3:.0f}' for lo, hi in BINS))
for name, v in summary.items():
    v = np.array(v).reshape(len(VIS), len(BINS))
    log(f'  {name:32s} ' + ' '.join(f'{x:+5.0f}' for x in v.mean(0)) + f'   spread across bins {np.ptp(v.mean(0)):.0f}')
(OUT/'star_check.txt').write_text('\n'.join(lines) + '\n')

# Is the lamp's curve right for stars with only the size of the time term different? Scale the time term by s.
log('\nCurve with the time term scaled by s (gains / (1 + s g_k)); gain 5 minus gain 2 (1e-4), mean of the six visits, '
    'per brightness bin; and the spread across bins')
stars = {}
for LAB in VIS:
    zz = np.load(D/f'reset_rows_{LAB}.npz')
    oot = (zz['p'] == 0) & zz['goodb']
    acc, n, i0 = 0, 0, 0
    for f in sorted(glob.glob(str(D/f'full_{LAB}_*-seg*.npz'))):
        q = np.load(f)
        m = oot[i0:i0 + len(q['blk'])]
        i0 += len(m)
        acc = acc + (q['blk'][m] - q['bgblk'][m][:, :, None, :]).sum(0, dtype=float)
        n += m.sum()
    stars[LAB] = (acc/n)[:, TR]
for key in ('B', 'C'):
    p = z[key]
    a, g = p[:NC], gvec(p[NC:], 109)[1:5]
    for s_ in (-0.5, 0, 0.25, 0.5, 0.75, 1.0):
        v = []
        for LAB, X in stars.items():
            pk = X[4].max(0)
            ok = np.ones(512, bool)
            ok[HOT] = False
            dQ = np.diff(Qinv(a, X), axis=0).sum(1)/(1 + s_*g[:, None])
            rel = dQ/dQ.mean(0) - 1
            v.append([np.median((rel[3] - rel[0])[ok & (pk >= lo) & (pk < hi)])*1e4 for lo, hi in BINS])
        v = np.mean(v, 0)
        log(f'  curve {key}, s = {s_:+.2f}: ' + ' '.join(f'{x:+5.0f}' for x in v) + f'   spread {np.ptp(v):.0f}')
(OUT/'star_check.txt').write_text('\n'.join(lines) + '\n')
