"""Spill onset: a pixel approaching full hands a growing fraction of its new charge to its neighbours before it fills.

fill_diag.py: between 38 and 50 kDN the peak pixel collects 1-3 % less than the model and the pixels one row either
side collect the difference (box sums are unaffected). Physical reading: the barrier around a filling pixel drops,
so the fraction of arriving charge that spills over rises steeply before the hard fill (after it, the known
0.6-0.9 passed-on fraction). Spill law, conserving, separately along rows and columns:
  pixel p hands s(X_p) F_p to each neighbour along the axis,  s(X) = sum_m b_m ((X - X0)_+ / 14 kDN)^m,  m = 1..3
(averaged over the group difference from its end levels), X0 = 36 kDN, so nothing changes below the onset.
Fitted with the curve (4 powers) + wells + coupling 1/2 rows, at ceilings 38, 45, 50 kDN; without TRAPPIST-1/WASP-39,
scored on them. Afterwards the 50-kDN misfit breakdown of fill_diag.py is repeated with the new model.
  python prism_multi/fill_onset.py [filled]   (from validation/, PYTHONPATH=prism_multi; 'filled': also drop group
  differences next to a full pixel, ceilings up to 55 kDN)
Output: runs/prism_multi/diff/fill_onset.txt, .npz
"""
import os

import numpy as np

import crds_compare as CC
import flow_law as FL
import joint_depletion as JD
import joint_light_share as LS
import joint_shared_law as SL

OUT = CC.OUT
X0, XW = 36e3, 14e3
C_OR = [CC.NP, CC.NP + 1, CC.NP + 2]                                  # onset along rows, m 1-3
C_OC = [CC.NP + 3, CC.NP + 4, CC.NP + 5]                              # along columns
NP = CC.NP + 6
OUT_TAG = ''
OLD = None
FLOW = [c for c in LS.BASE if c not in SL.C_CUR]
lines = []


CEILINGS = (38e3, 45e3, 50e3)
_validity_level = FL.validity


def validity_filled(X, reach):
    """Level ceiling as before, and also no full pixel within reach: a pixel is full from the group difference in
    which its new charge falls below 50 % of its first (a partial fill within the group counts) (above 25 kDN). HATS-72 clamps at 41.6-48 kDN, so a level
    ceiling alone admits group differences next to a clamped pixel."""
    ok, _ = _validity_level(X, reach)
    dX = np.diff(X, axis=0)
    full = np.cumsum((dX < 0.5*np.maximum(dX[:1], 1)) & (X[:-1] > 25e3), axis=0) > 0
    nb = full.copy()
    for dr in range(-reach, reach + 1):
        for dc in (-1, 0, 1):
            nb |= FL.shift(full, dr, dc)
    ok &= np.cumprod(~nb, axis=0).astype(bool)
    Fobs = (dX*ok).sum(0)/np.maximum(ok.sum(0), 1)
    return ok, Fobs


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def onset_columns(X, F):
    out = []
    for dr, dc in ((1, 0), (0, 1)):
        for m in (1, 2, 3):
            g = np.maximum(X - X0, 0)/XW
            s = 0.5*(g[1:]**m + g[:-1]**m)*F[None]                    # charge p hands each neighbour per group
            out.append(FL.shift(s, dr, dc) + FL.shift(s, -dr, -dc) - 2*s)
    return out


def raw_columns(P):
    dX, cols = CC.raw_columns(P)
    return dX, cols + onset_columns(P['X'], P['F'])


def design(P):
    dX, cols = raw_columns(P)
    D = SL.whiten_ids(P, dX, cols)
    B = np.column_stack([D['y'], D['A']])
    D['G'] = B.T @ B
    D['n'] = len(D['y'])
    return D


def spill(b, X):
    g = np.maximum(X - X0, 0)/XW
    return sum(bm*g**(m + 1) for m, bm in enumerate(b))


def main():
    vf = FL.visit_files()
    vis = sorted(vf)
    istr = [v for v in vis if not v.startswith(JD.HELD)]
    iste = [v for v in vis if v.startswith(JD.HELD)]
    cur = SL.C_CUR[:4]
    sets = {'curve + flow': cur + FLOW, '+ onset rows': cur + FLOW + C_OR,
            '+ onset rows + cols': cur + FLOW + C_OR + C_OC}
    grid = np.array([38, 42, 46, 50])*1e3
    saved = {}
    for lf in CEILINGS:
        FL.LFILL = lf
        data = {v: design(JD.prepare(v, vf)) for v in vis}
        Gtr, ntr = SL.gsum([data[v] for v in istr])
        Gte, nte = SL.gsum([data[v] for v in iste])
        Gall, nall = SL.gsum([data[v] for v in vis])
        log(f'\n=== ceiling {lf/1e3:.0f} kDN: {ntr} training, {nte} held-out whitened group differences')
        for name, cols in sets.items():
            T = SL.T_of(NP, cols)
            q, c2 = SL.fitG(Gtr, T, np.zeros(NP))
            th = T @ q
            tha = T @ SL.fitG(Gall, T, np.zeros(NP))[0]
            txt = (f'  {name:22s} chi2/n {c2/ntr:8.5f}  held-out {SL.chiG(Gte, nte, th):8.5f}   curve % at 38/45/50 '
                   + ' '.join(f'{SL.curve(tha[SL.C_CUR], x)*100:+.2f}' for x in (38e3, 45e3, 50e3)))
            if C_OR[0] in cols:
                txt += '   spill rows % at ' + '/'.join(f'{x/1e3:.0f}' for x in grid) + ' ' + ' '.join(
                    f'{spill(tha[C_OR], x)*100:+.2f}' for x in grid)
            if C_OC[0] in cols:
                txt += '   cols ' + ' '.join(f'{spill(tha[C_OC], x)*100:+.2f}' for x in grid)
            if OLD is not None and f'{lf:.0f}|{name}|train' in OLD.files:
                txt += f'   [previous 23-visit fit on this held-out: {SL.chiG(Gte, nte, OLD[f"{lf:.0f}|{name}|train"]):8.5f}]'
            log(txt)
            saved[f'{lf:.0f}|{name}'] = tha
            saved[f'{lf:.0f}|{name}|train'] = th
        del data
    np.savez(OUT/f'fill_onset{OUT_TAG}.npz', **saved)
    (OUT/f'fill_onset{OUT_TAG}.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    import sys
    if 'filled' in sys.argv:
        FL.validity = validity_filled
        CEILINGS = (38e3, 45e3, 50e3, 55e3)
        OUT_TAG = '_filled'
    if os.environ.get('PRISM_ARCHIVE'):
        f = OUT/f'fill_onset{OUT_TAG}.npz'
        OLD = np.load(f) if f.exists() else None
        OUT_TAG += '_arch'
    main()
