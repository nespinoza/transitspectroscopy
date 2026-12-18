"""Per-pixel flags with the spill modelled: keep every pixel's group differences up to ITS OWN limit, and predict the
charge that flagged (above-limit or full) neighbours push into it.

Until now (filled validity) a group difference was used only if no pixel within 6 rows / 1 column had passed the
ceiling or filled: in a bright column one pixel above 50 kDN removes the whole column. Here:
  validity   a pixel's group differences count while its own level is below LFILL and it is not full; its
             neighbours may be anything.
  flagged p  from the group difference in which p passes LFILL (or fills below it, as HATS-72's low clamps do).
  deficit    out_p,k = F_p - dX_p,k for flagged p (F_p its light per group from its own valid group differences;
             what it no longer collects) -- observed, so a pipeline can compute it per integration.
  spill      q receives sum over flagged p of c_o out_p,k, by offset o = q - p (all conserving on the receiving side;
             p's own flagged group differences are not fitted):
               S_R1   rows +-1                 S_SIDE  rows +-1, x (w_q - 1/2): w_q = F_q/(F_q + F of p's other row
               S_DIR  rows +-1, +1 minus -1             neighbour) -- the side where p's light lies takes more
               S_R2   rows +-2                 S_C1    columns +-1           S_DG  diagonals
  existing terms (curve, flows, wells, onset, drift) are computed on levels clipped at LFILL, so a flagged pixel
             looks like a pixel at the limit to them (no extrapolation of laws fitted below it).
Fits: drift model M2 with and without the spill terms, 10 sigma clip, training as retrain_defaults.py.
Scores (chi2/n all pixels / clipped): H1, H2, WASP-19 b, train; and on the group differences this validity adds (next
to a flagged pixel) against the ones the old validity already had.
Routing ('route'): a flagged pixel cannot hold what its flagged neighbours spill into it either, so it passes that
on: deficits iterated with the direct fit's coefficients, the spill columns rebuilt from them, all models refitted.
  PRISM_ARCHIVE=1 python prism_multi/spill_model.py [L=50000] [route]   (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/spill_model_<L>k[_route].{txt,npz}; caches runs/prism_multi/diff/robust/spill_<L>k[_route]/
"""
import re
import sys
from pathlib import Path

import numpy as np

import direction_test as DT
import fill_onset as FO
import flow_law as FL
import joint_depletion as JD
import joint_shared_law as SL
import robust_fit as RF

OUT = Path('runs/prism_multi/diff')
LIM = float(next((a.split('=')[1] for a in sys.argv[1:] if a.startswith('L=')), 5e4))
BASE_TAG = f'spill_{LIM/1e3:.0f}k'
ROUTED = 'route' in sys.argv
TAG = BASE_TAG + ('_route' if ROUTED else '')
SUF = f'{LIM/1e3:.0f}k' + ('_route' if ROUTED else '')
S_R1, S_SIDE, S_DIR, S_R2, S_C1, S_DG = range(DT.NP, DT.NP + 6)
NP = DT.NP + 6
SNAMES = ['rows+-1', 'side', 'direction', 'rows+-2', 'cols+-1', 'diagonals']
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def own_full(X):
    dX = np.diff(X, axis=0)
    return np.cumsum((dX < 0.5*np.maximum(dX[:1], 1)) & (X[:-1] > 25e3), axis=0) > 0


def flagged(X):
    return np.cumsum((X[1:] >= FL.LFILL) | own_full(X), axis=0) > 0


def validity_own(X, reach):
    ok = ~flagged(X)
    dX = np.diff(X, axis=0)
    Fobs = (dX*ok).sum(0)/np.maximum(ok.sum(0), 1)
    return ok, Fobs


def sh(a, dr, dc):
    """value of the pixel at q - (dr, dc), placed at q"""
    return np.roll(np.roll(a, dr, -2), dc, -1)


def spill_terms(out, F):
    """the six spill columns (charge each pixel receives, per unit coefficient) for source deficits out"""
    up, dn = sh(out, 1, 0), sh(out, -1, 0)                           # from p = q - 1 (q above p), p = q + 1
    w_up = F/np.maximum(F + sh(F, 2, 0), 1)                            # q = p + 1: share of p's two row neighbours
    w_dn = F/np.maximum(F + sh(F, -2, 0), 1)
    return [up + dn, up*(w_up[None] - 0.5) + dn*(w_dn[None] - 0.5), up - dn,
            sh(out, 2, 0) + sh(out, -2, 0), sh(out, 0, 1) + sh(out, 0, -1),
            sh(out, 1, 1) + sh(out, 1, -1) + sh(out, -1, 1) + sh(out, -1, -1)]


def deficits(X, F, th=None, nit=12):
    """out_p,k of flagged pixels: F_p - dX_p,k; with th (routing), plus what p receives from its flagged neighbours,
    which a flagged pixel cannot hold either and passes on (iterated to convergence)"""
    fl = flagged(X)
    dX = np.diff(X, axis=0)
    Fd = np.where(F > 0, F, X[1] - X[0])
    out0 = np.where(fl, Fd[None] - dX, 0.0)
    out = out0
    if th is not None:
        c = th[DT.NP:NP]
        for _ in range(nit):
            rec = sum(cj*sj for cj, sj in zip(c, spill_terms(out, F)))
            out = out0 + np.where(fl, np.maximum(rec, 0), 0)
    return out


ROUTE = None                                                           # theta for routed deficits (None: direct)
ROUTE_FROM = '+ light side'


def spill_columns(X, F):
    return spill_terms(deficits(X, F, ROUTE), F)


def old_nk(X):
    """group differences the filled validity (reach 6 rows) keeps, per pixel"""
    ok, _ = FO.validity_filled(X, JD.REACH)
    return ok.sum(0)


def build(vf):
    d = RF.cache_dir(TAG)
    for i, v in enumerate(sorted(vf)):
        f = d/f'{v}.npz'
        if f.exists():
            continue
        P = JD.prepare(v, vf)
        X = P['X']
        Xc = np.minimum(X, LIM)
        Pc = dict(P, X=Xc)
        _, cols = FO.raw_columns(Pc)
        cols = cols + DT.drift_columns(Xc, P['F']) + spill_columns(X, P['F'])
        D = SL.whiten_ids(P, np.diff(X, axis=0), cols)
        nko = old_nk(X)
        near = np.zeros(X.shape[1:], bool)
        fl = flagged(X).any(0)
        for dr in (-2, -1, 0, 1, 2):
            for dc in (-1, 0, 1):
                near |= sh(fl, dr, dc)
        np.savez(f, y=D['y'].astype(np.float32), A=D['A'].astype(np.float32), pid=D['pid'].astype(np.int32),
                 F=P['F'].ravel().astype(np.float32), L=np.minimum(X[-1], LIM).ravel().astype(np.float32),
                 nko=nko.ravel().astype(np.int16), near=near.ravel())
        if i % 10 == 0:
            print(f'  built {i + 1}/{len(vf)} {v}', flush=True)


def build_route(vf, th):
    """cache TAG_route: the base cache with its spill columns recomputed from routed deficits (theta th)"""
    global ROUTE
    ROUTE = th
    d0, d = RF.cache_dir(BASE_TAG), RF.cache_dir(TAG)
    for i, v in enumerate(sorted(vf)):
        f = d/f'{v}.npz'
        if f.exists():
            continue
        z = dict(np.load(d0/f'{v}.npz'))
        P = JD.prepare(v, vf)
        D = SL.whiten_ids(P, np.diff(P['X'], axis=0), spill_columns(P['X'], P['F']))
        assert np.array_equal(D['pid'], z['pid'])
        z['A'] = np.column_stack([z['A'][:, :DT.NP], D['A'].astype(np.float32)])
        np.savez(f, **z)
        if i % 20 == 0:
            print(f'  routed {i + 1}/{len(vf)} {v}', flush=True)


def row_k(pid):
    """position of each whitened row inside its pixel's run (= its group difference index)"""
    start = np.r_[0, np.where(np.diff(pid) != 0)[0] + 1]
    run = np.diff(np.r_[start, len(pid)])
    return np.arange(len(pid)) - np.repeat(start, run)


def score_split(vs, th):
    """chi2/n on the group differences the old validity kept vs the ones it did not (near a flagged pixel)"""
    a = b = na = nb = 0
    for v in vs:
        z = np.load(RF.cache_dir(TAG)/f'{v}.npz')
        r2 = (z['y'] - z['A'].astype(float) @ th)**2
        new = row_k(z['pid']) >= z['nko'][z['pid']]
        a += r2[~new].sum()
        na += (~new).sum()
        b += r2[new].sum()
        nb += new.sum()
    return a/max(na, 1), b/max(nb, 1), na, nb


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375', 'wd1856534')
    FL.LFILL = LIM
    FL.validity = validity_own
    vf = FL.visit_files()
    log(f'limit {LIM/1e3:.0f} kDN, own validity; building {len(vf)} designs ({TAG})')
    if ROUTED:
        th0 = np.load(OUT/f'spill_model_{LIM/1e3:.0f}k.npz')[ROUTE_FROM]
        log(f'routed deficits with the direct fit "{ROUTE_FROM}"')
        build_route(vf, th0)
    else:
        build(vf)
    new = lambda v: bool(re.search(r'_\d{5}o\d{3}e', v))                         # noqa: E731
    held = [v for v in vf if v.startswith(JD.HELD)] + ['wasp19b']
    train = [v for v in vf if v not in held]
    SCS = {'H1': [v for v in held if v.startswith(JD.HELD) and not new(v)], 'H2': [v for v in held if new(v)],
           'WASP-19 b': ['wasp19b'], 'train': train}
    M2 = SL.C_CUR[:4] + FO.FLOW + FO.C_OR + FO.C_OC + DT.D_ROW + DT.D_COL
    MODELS = {'M2, no spill terms': M2,
              '+ spill rows, rows+-2, cols, diagonals': M2 + [S_R1, S_R2, S_C1, S_DG],
              '+ light side': M2 + [S_R1, S_SIDE, S_R2, S_C1, S_DG],
              '+ light side + direction': M2 + [S_R1, S_SIDE, S_DIR, S_R2, S_C1, S_DG]}
    saved = {}
    for name, cols in MODELS.items():
        T = SL.T_of(NP, cols)
        th, thr, frac, nit = RF.fit(TAG, train, T, True, k=10.0, maxit=15)
        saved[name] = th
        cells = []
        for k, vs in SCS.items():
            a, b, d = RF.score(TAG, vs, th, thr)
            cells.append(f'{k} {a:.5f}/{b:.5f}')
        log(f'\n{name}  [{frac*100:.2f} % train pixels dropped, {nit} it]\n  ' + ' | '.join(cells))
        for k in ('H1', 'H2', 'train'):
            a, b, na, nb = score_split(SCS[k], th)
            log(f'  {k:5s} group differences the old validity kept {a:.5f} ({na}), added next to flagged pixels '
                f'{b:.5f} ({nb})')
        log('  spill coefficients: ' + ' '.join(f'{n} {th[j]:+.3f}' for n, j in zip(SNAMES, range(DT.NP, NP))
                                                 if j in cols))
        np.savez(OUT/f'spill_model_{SUF}.npz', **saved)
    (OUT/f'spill_model_{SUF}.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
