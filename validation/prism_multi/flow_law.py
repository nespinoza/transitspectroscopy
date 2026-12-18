"""Shared pieces for the charge-flow-law tests: loader of median ramps (all rows) and the flow terms.

Flow between neighbours p and q during a group interval (conserving: what p loses, q gains):
    f_pq = sum_j a_d,j D_j(u_p, u_q) W_pq,      u = X/6e4 at the middle of the group interval,
with antisymmetric shapes D_j (u_p - u_q, u_p^2 - u_q^2, u_p^3 - u_q^3, u_p^4 - u_q^4, u_p u_q (u_p - u_q)) and a rate
weight W: the mean light of the pair ('mean'), or the light falling on the fuller pixel, i.e. the charge that is
being deflected ('send'), or none: a leak of stored charge that only grows with time ('none', x 1e3 DN). The net term of pixel p is -sum_q f_pq (one coefficient per offset class d and shape j).
"""
import glob
import json
import os
import re
from pathlib import Path

import numpy as np

SC, LFILL, SKIP_S = 6e4, 38e3, 80.0
# Levels (2026-12-13, "observed wins"): a pixel's level at each read is what it recorded, raw - superbias - background
# rows, counted from the reset. Until then the models rebuilt it from group differences, R - R0 + (R1 - R0), which
# assumes the first read holds one group difference of charge. Bright pixels already compress between the first two
# reads, so that put them 2-5.5 kDN low in WASP-39 (0.3-2 kDN in TRAPPIST-1): the curve was read too low and the
# saturated bins came out 1000-1800 ppm too shallow (flag_pipeline_levels.py). PRISM_LEVELS=rebuilt reproduces the
# results from before; the parameters of the shared law (M2) are kept per convention (m2_theta).
LEVELS = os.environ.get('PRISM_LEVELS', 'recorded')
RW = np.arange(4, 28)
HOT = np.array([124, 125, 126, 129, 130, 131, 256, 257, 258])
OFFS = {'1 row': [(1, 0), (-1, 0)], '2 rows': [(2, 0), (-2, 0)], '3 rows': [(3, 0), (-3, 0)],
        '1 col': [(0, 1), (0, -1)], 'diag': [(1, 1), (1, -1), (-1, 1), (-1, -1)]}
SHAPES = {'p1': lambda a, b: a - b, 'p2': lambda a, b: a**2 - b**2, 'p3': lambda a, b: a**3 - b**3,
          'p4': lambda a, b: a**4 - b**4, 'x21': lambda a, b: a*b*(a - b)}
WEIGHTS = ('mean', 'send', 'none')


# archive exposures left out: VHS 1256 b (program 3375) has 12 integrations per exposure, so its blocks hold 1-2
# integrations and the cosmic-ray rejection cannot work (chi2/n 0.19 against 0.003-0.02 for every other visit)
# WASP-103 (program 5022): acquired on an offset star (WASP-103TA, ~17" away) and slewed; its trace lands at row 16.7,
# two rows from every other target (0.2", same subarray; a placement error of the offset slew), and the shared law misfits
# it 3-4x already at 38 kDN; adding it makes the held-out TRAPPIST-1 error 13% worse, so it is left out of the shared fit
ARCH_EXCLUDE = ('vhs1256b_03375', 'wasp103_05022')


def visit_files():
    vs = {}
    arch = glob.glob('runs/prism_multi/archive/arch_*-seg*.npz') if os.environ.get('PRISM_ARCHIVE') else []
    for f in sorted(glob.glob('runs/prism_multi/full/full_*-seg*.npz')
                    + glob.glob('runs/prism_multi/frame/frame_*-seg*.npz') + arch):
        if f.endswith('.part.npz'):
            continue
        name = re.sub(r'-seg\d+\.npz$', '', Path(f).name)
        v = re.sub(r'_\d{5}_\d{5}$', '', name.split('_', 1)[1])
        if Path(f).name.startswith('frame_') and v == 'ph2':
            v = v + '_' + name.split('_')[-2]
        if v.startswith(ARCH_EXCLUDE):
            continue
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


# Bad pixels: their levels are replaced like the outliers in bad_fix (so the neighbours' charge-movement terms see a
# sensible level) and JD.prepare leaves them out of the fit. Source (env PRISM_BAD, default 'screen'):
#   'screen'  pixel_screen.py, per visit, from the data (light profile along the row and normalised ramp shape at
#             matched level vs the row neighbours); catches pixels that misbehave in one visit only
#   'dq'      the CRDS mask DO_NOT_USE bit (static, conservative: most flagged lit pixels look normal)
#   'none'    as recorded (results before 2026-12-12). DQ_FIX = False is the same as 'none'.
# WASP-103's trace lies on (18, 59) dead, (18, 60) RC and (18, 120) dead, which made 78 % of its chi2 when unmasked.
DQ_FIX = True
BAD = os.environ.get('PRISM_BAD', 'screen')
_SCREEN = {}


def visit_of(files):
    name = re.sub(r'-seg\d+\.npz$', '', Path(files[0]).name)
    v = re.sub(r'_\d{5}_\d{5}$', '', name.split('_', 1)[1])
    if Path(files[0]).name.startswith('frame_') and v == 'ph2':
        v = v + '_' + name.split('_')[-2]
    return v


def dq_bad(files):
    none = np.zeros((len(RW), 512), bool)
    if not DQ_FIX or BAD == 'none':
        return none
    if BAD == 'dq':
        z = np.load(files[0])
        return (z['mask_dq'][RW] & 1).astype(bool) if 'mask_dq' in z.files else none
    if not _SCREEN:
        _SCREEN.update(np.load('runs/prism_multi/diff/pixel_screen.npz'))
    v = visit_of(files)
    if f'prof|{v}' not in _SCREEN:
        raise KeyError(f'{v} not in pixel_screen.npz: run prism_multi/pixel_screen.py')
    return _SCREEN[f'prof|{v}'] | _SCREEN[f'shape|{v}']


def bad_fix(X, flagged=None):
    g = X[1] - X[0]
    nb = np.stack([np.roll(g, s, axis=1) for s in (-2, -1, 1, 2)])
    m = np.median(nb, axis=0)
    s = 1.4826*np.median(np.abs(nb - m), axis=0)
    bad = np.abs(g - m) > 8*np.maximum(s, 0.15*np.abs(m)) + 30
    bad[:, HOT] = False
    if flagged is not None:
        bad |= flagged
    Xn = np.median(np.stack([np.roll(X, s_, axis=-1) for s_ in (-2, -1, 1, 2)]), axis=0)
    return np.where(bad[None], Xn, X)


def level_of(R, axis=0):
    """levels of reads R (raw - superbias - background rows), reads along axis: recorded (default) or rebuilt"""
    if LEVELS == 'recorded':
        return R
    R0, R1 = np.take(R, [0], axis=axis), np.take(R, [1], axis=axis)
    return R - R0 + (R1 - R0)


def m2_theta(ceiling=50e3):
    """the shared law M2 (curve, flows, drift), fitted on levels of the current convention"""
    f = Path('runs/prism_multi/diff')/('retrain_recorded.npz' if LEVELS == 'recorded' else 'retrain_defaults.npz')
    return np.load(f)[f'{ceiling:.0f}|M2 clip|train']


def levels(v, vf=None):
    files = (vf or visit_files())[v]
    R, nint = median_ramp(files)
    return bad_fix(level_of(R), dq_bad(files)), nint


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
