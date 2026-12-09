"""Shared pieces for the charge-flow-law tests: loader of median ramps (all rows) and the flow terms.

Flow between neighbours p and q during a group interval (conserving: what p loses, q gains):
    f_pq = sum_j a_d,j D_j(u_p, u_q) W_pq,      u = X/6e4 at the middle of the group interval,
with antisymmetric shapes D_j (u_p - u_q, u_p^2 - u_q^2, u_p^3 - u_q^3, u_p^4 - u_q^4, u_p u_q (u_p - u_q)) and a rate
weight W: the mean light of the pair ('mean'), or the light falling on the fuller pixel, i.e. the charge that is
being deflected ('send'), or none: a leak of stored charge that only grows with time ('none', x 1e3 DN). The net term of pixel p is -sum_q f_pq (one coefficient per offset class d and shape j).
"""
import glob
import json
import re
from pathlib import Path

import numpy as np

SC, LFILL, SKIP_S = 6e4, 38e3, 80.0
RW = np.arange(4, 28)
HOT = np.array([124, 125, 126, 129, 130, 131, 256, 257, 258])
OFFS = {'1 row': [(1, 0), (-1, 0)], '2 rows': [(2, 0), (-2, 0)], '3 rows': [(3, 0), (-3, 0)],
        '1 col': [(0, 1), (0, -1)], 'diag': [(1, 1), (1, -1), (-1, 1), (-1, -1)]}
SHAPES = {'p1': lambda a, b: a - b, 'p2': lambda a, b: a**2 - b**2, 'p3': lambda a, b: a**3 - b**3,
          'p4': lambda a, b: a**4 - b**4, 'x21': lambda a, b: a*b*(a - b)}
WEIGHTS = ('mean', 'send', 'none')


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
    return np.average(meds, axis=0, weights=nbs), sum(nbs)*int(z['block'])


def bad_fix(X):
    g = X[1] - X[0]
    nb = np.stack([np.roll(g, s, axis=1) for s in (-2, -1, 1, 2)])
    m = np.median(nb, axis=0)
    s = 1.4826*np.median(np.abs(nb - m), axis=0)
    bad = np.abs(g - m) > 8*np.maximum(s, 0.15*np.abs(m)) + 30
    bad[:, HOT] = False
    Xn = np.median(np.stack([np.roll(X, s_, axis=-1) for s_ in (-2, -1, 1, 2)]), axis=0)
    return np.where(bad[None], Xn, X)


def levels(v, vf=None):
    R, nint = median_ramp((vf or visit_files())[v])
    return bad_fix(R - R[:1] + (R[1] - R[0])), nint


def shift(a, dr, dc):
    """a[..., r + dr, c + dc] at [..., r, c] (wraps; edges are excluded by the pixel selection)."""
    return np.roll(np.roll(a, -dr, -2), -dc, -1)


def validity(X, reach):
    nbmax = X.copy()
    for dr in range(-reach, reach + 1):
        for dc in (-1, 0, 1):
            nbmax = np.maximum(nbmax, shift(X, dr, dc))
    ok = np.cumprod(nbmax[1:] < LFILL, axis=0).astype(bool)
    dX = np.diff(X, axis=0)
    Fobs = (dX*ok).sum(0)/np.maximum(ok.sum(0), 1)
    return ok, Fobs


def flow_terms(X, Fobs, names=None):
    """Net conserving flow term of every pixel, {(offset, shape, weight): (ng-1, nr, nc)}."""
    u = 0.5*(X[1:] + X[:-1])/SC
    out = {}
    for d, offs in OFFS.items():
        for sname, fn in SHAPES.items():
            for w in WEIGHTS:
                if names is not None and (d, sname, w) not in names:
                    continue
                z = np.zeros_like(u)
                for dr, dc in offs:
                    uq = shift(u, dr, dc)
                    D = fn(u, uq)
                    if w == 'none':                                  # stored charge leaking: per group, no light factor
                        W = 1e3
                    elif w == 'mean':
                        W = 0.5*(Fobs + shift(Fobs, dr, dc))[None]
                    else:                                            # light on the fuller pixel of the pair
                        W = np.where(u >= uq, Fobs[None], shift(Fobs, dr, dc)[None])
                    z -= D*W
                out[(d, sname, w)] = z
    return out
