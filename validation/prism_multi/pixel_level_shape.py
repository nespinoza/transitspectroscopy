"""Per-pixel response deviation with a flexible level shape: a real pixel property once compared at the same level?

leftover_vs_level.py: the current best model's per-pixel leftover grows with the level a pixel reaches (at fixed
light 0.08 % below 20 kDN -> 0.5 % at 42-47 kDN). Per-pixel u, u^2 terms (pixel_response_fit) and per-boundary
strengths (pixel_boundary_fit) fitted at the usual trace position agree between halves of the visits (r 0.7-0.9) but
not with the off-centre visits (r ~ 0.2), whose pixels reach other levels; with a wrong level shape, coefficients
measured over different level ranges differ even for a real pixel property.
Model (the shared law held at the current best theta, so a pixel without data keeps the current curve):
   Q_p(X) = X (1 + curve(X) + f_p(X)),   f_p(X) = sum_j a_(p,j) (X - k_j)_+ / 10 kDN,  knots k = 0, 20, 30, 36, 42 kDN
(f piecewise linear in level, f(0) = 0), column -d(X (X - k_j)_+/10k); Gaussian prior a ~ N(0, SIG^2).
(1) Comparison at matched level: f_p fitted separately from usual-position visits U (halves U1 / U2; 8-visit
    subsets Ua / Ub, the size of O) and off-centre visits O; for each pixel constrained by both, f evaluated at
    X* = the lower of the two maximum levels reached, binned by X*. Data-dominated pixels only (posterior sd of
    f(X*) < half its prior sd in both fits).
(2) Prediction: f_p from the usual-position training visits, used up to the level its training light reached and
    held constant above it; scored on held-out usual visits and on all off-centre visits (never in this training).
  PRISM_ARCHIVE=1 python prism_multi/pixel_level_shape.py [cmp]     (cmp: comparison only; from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/pixel_level_shape.{txt,npz}; columns cached in runs/prism_multi/diff/robust/knot_screen/
With recorded levels (flow_law.LEVELS, the default since 2026-12-14): the recorded M2 (FL.m2_theta), cache screen_rec,
knot columns in robust/knot_rec/, outputs pixel_level_shape_rec.*. PRISM_LEVELS=rebuilt reproduces the 12 December run.
"""
import re
import sys
from pathlib import Path

import numpy as np

import fill_onset as FO
import flow_law as FL
import joint_depletion as JD
import joint_shared_law as SL
import pixel_boundary_compare as PC
import pixel_response_fit as PR
import residual_maps as RM
import robust_fit as RF

KN = np.array([0, 20e3, 30e3, 36e3, 42e3])
NK = len(KN)
NPIX = 24*512
SIGS = (0.001, 0.003, 0.01)
SIG_CMP = 0.003
CUT = float(next((a[4:] for a in sys.argv if a.startswith("cut=")), 0.5))   # posterior sd < CUT x prior sd
REC = FL.LEVELS == 'recorded'                    # recorded levels (2026-12-14): recorded M2, cache screen_rec
if REC:
    PR.TAG = 'screen_rec'
KDIR = Path('runs/prism_multi/diff/robust/' + ('knot_rec' if REC else 'knot_screen'))
SUF = '_rec' if REC else ''
OUT = Path('runs/prism_multi/diff')
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def basis(X):
    return np.stack([np.maximum(X - k, 0)/1e4 for k in KN], -1)


def knot_columns(P, cap=None):
    X = P['X']
    Xc = X if cap is None else np.minimum(X, cap.reshape(X.shape[1:])[None])
    B = basis(Xc)
    return [-np.diff(X*B[..., j], axis=0) for j in range(NK)]


def build(vf):
    KDIR.mkdir(parents=True, exist_ok=True)
    for i, v in enumerate(sorted(vf)):
        f = KDIR/f'{v}.npz'
        if f.exists():
            continue
        P = JD.prepare(v, vf)
        D = SL.whiten_ids(P, np.diff(P['X'], axis=0), knot_columns(P))
        np.savez(f, K=D['A'].astype(np.float32), y=D['y'].astype(np.float32))
        if i % 20 == 0:
            print(f'  built {i + 1}/{len(vf)} {v}', flush=True)


KC = {}


def loadK(v):
    if v not in KC:
        z = np.load(KDIR/f'{v}.npz')
        y0 = PR.load(v)[0]
        assert len(z['y']) == len(y0) and np.allclose(z['y'], y0, rtol=1e-4, atol=1e-3), v
        KC[v] = z['K']
    return KC[v].astype(float)


def fit(vs, th, sig):
    gram = np.zeros((NPIX, NK, NK))
    rhs = np.zeros((NPIX, NK))
    lmax = np.zeros(NPIX)
    lmin = np.full(NPIX, np.inf)
    c2 = n = 0
    for v in vs:
        y, A, pid, FL_ = PR.load(v)
        r = y - A @ th
        c2 += (r**2).sum()
        n += len(r)
        Kc = loadK(v)
        u = np.unique(pid)
        lmax[u] = np.maximum(lmax[u], np.minimum(FL_[1][u], FL.LFILL))
        lmin[u] = np.minimum(lmin[u], FL_[0][u])                       # lowest level sampled ~ one group of light
        for s in range(NK):
            rhs[:, s] += np.bincount(pid, Kc[:, s]*r, NPIX)
            for t in range(s, NK):
                gram[:, s, t] += np.bincount(pid, Kc[:, s]*Kc[:, t], NPIX)
    iu = np.triu_indices(NK, 1)
    gram[:, iu[1], iu[0]] = gram[:, iu[0], iu[1]]
    s2 = c2/n
    lam = s2/sig**2
    C = np.linalg.inv(gram + lam*np.eye(NK)[None])
    a = np.einsum('pst,pt->ps', C, rhs)
    has = gram[:, 0, 0] > 0
    a[~has] = 0
    return dict(a=a, cov=C*s2, lmax=lmax, lmin=lmin, has=has)


def f_at(fr, X):
    b = basis(X)                                                       # (NPIX, NK)
    val = (fr['a']*b).sum(1)
    sd = np.sqrt(np.einsum('ps,pst,pt->p', b, fr['cov'], b))
    return val, sd


def df(fr, Xa, Xb):
    """f(Xb) - f(Xa) and its posterior sd: the part of f the data fix (a constant is degenerate with the light)."""
    b = basis(Xb) - basis(Xa)
    return (fr['a']*b).sum(1), np.sqrt(np.einsum('ps,pst,pt->p', b, fr['cov'], b)), b


def compare(f1, f2, sig, lo, hi):
    """Delta f over the level range both fits sample: from the higher of the two lowest levels to the lower of the
    two highest; binned by the top of that range; ranges shorter than 8 kDN skipped."""
    X = np.minimum(f1['lmax'], f2['lmax'])
    Xa = np.maximum(f1['lmin'], f2['lmin'])
    m = f1['has'] & f2['has'] & (X >= lo) & (X < hi) & (X - Xa > 8e3)
    Xa = np.where(m, Xa, 0)
    v1, s1, b = df(f1, Xa, X)
    v2, s2, _ = df(f2, Xa, X)
    psd = sig*np.linalg.norm(b, axis=1)
    m &= (s1 < CUT*psd) & (s2 < CUT*psd)
    return (np.corrcoef(v1[m], v2[m])[0, 1], int(m.sum()), np.std(v1[m])*100) if m.sum() >= 20 else (np.nan, int(m.sum()), np.nan)


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375', 'wd1856534') if REC else ('vhs1256b_03375',)   # as each cache was built
    FL.validity = FO.validity_filled
    FL.LFILL = 50e3
    vf = FL.visit_files()
    build(vf)
    th = FL.m2_theta() if REC else RM.theta()
    cen = {v: PC.centre(PR.load(v)[3][0]) for v in vf}
    med = np.median(list(cen.values()))
    held = [v for v in vf if v.startswith(JD.HELD)]
    U = sorted(v for v in vf if abs(cen[v] - med) < 0.25 and v not in held)
    O = sorted(v for v in vf if abs(cen[v] - med) > 0.8)
    rng = np.random.default_rng(1)
    p = rng.permutation(U)
    U1, U2 = sorted(p[::2]), sorted(p[1::2])
    log(f'knots {KN/1e3} kDN; usual-position training visits {len(U)}; off-centre {len(O)}: '
        + ', '.join(f'{v} {cen[v]:.2f}' for v in O))
    # (1) comparison at matched level
    fr = {k: fit(vs, th, SIG_CMP) for k, vs in (('U', U), ('U1', U1), ('U2', U2), ('O', O))}
    subs = []
    for i in range(5):
        q = rng.permutation(U)
        subs.append((fit(sorted(q[:len(O)]), th, SIG_CMP), fit(sorted(q[len(O):2*len(O)]), th, SIG_CMP)))
    log(f'\n(1) Delta f_p over the common level range, binned by its top X* (prior {SIG_CMP} per 10 kDN); r (n pixels, rms Delta f in %)')
    log(f'  {"X* bin":12s} {"r(U1,U2)":>22s} {"r(Ua,Ub) 8 vs 8":>22s} {"r(U,O)":>22s} {"r(Ua,O)":>10s}')
    for lo, hi in ((15e3, 25e3), (25e3, 32e3), (32e3, 38e3), (38e3, 44e3), (44e3, 51e3)):
        a = compare(fr['U1'], fr['U2'], SIG_CMP, lo, hi)
        b = compare(fr['U'], fr['O'], SIG_CMP, lo, hi)
        rs = [compare(x, y, SIG_CMP, lo, hi) for x, y in subs]
        ro = [compare(x, fr['O'], SIG_CMP, lo, hi) for x, _ in subs]
        log(f'  {lo/1e3:4.0f}-{hi/1e3:2.0f} kDN  {a[0]:+.3f} ({a[1]:4d}, {a[2]:.2f}%)  '
            f'{np.nanmean([r[0] for r in rs]):+.3f} ({int(np.mean([r[1] for r in rs])):4d})        '
            f'{b[0]:+.3f} ({b[1]:4d}, {b[2]:.2f}%)  {np.nanmean([r[0] for r in ro]):+.3f}')
    if 'cmp' in sys.argv:                                               # comparison only
        (OUT/f'pixel_level_shape{SUF}_cmp.txt').write_text('\n'.join(lines) + '\n')
        return
    # (2) prediction
    new = lambda v: bool(re.search(r'_\d{5}o\d{3}e', v))                         # noqa: E731
    SCS = {'H1 T1': [v for v in held if not new(v) and v.startswith('trappist1')], 'WASP-39': ['wasp39'],
           'H2': [v for v in held if new(v)], 'TOI-4010 x3': [v for v in vf if v.startswith('toi4010')],
           'WASP-19 b': ['wasp19b'], 'WASP-103 x3': [v for v in vf if v.startswith('wasp103')],
           'other off-centre': [v for v in O if not v.startswith(('toi4010', 'wasp19b', 'wasp103'))]}
    allv = sorted(set(sum(SCS.values(), [])))
    thr0, _ = PR.thresholds(th, U)
    keep = {}
    for v in allv:
        u, _, rs_, Fu = RF.pixel_scores(*PR.load(v)[:3], PR.load(v)[3], th)
        keep[v] = u[~thr0.bad(rs_, Fu)]
    cols = {}
    for v in allv:                                                      # capped knot columns need the raw levels
        P = JD.prepare(v, vf)
        cols[v] = P
    log('\n(2) prediction, f_p from the usual-position training visits, held constant above the training level; '
        'chi2/n all pixels / pixels kept by the current best clip')

    def score(name, fr_):
        cells = []
        for k, vs in SCS.items():
            c2 = n = c2k = nk = 0
            for v in vs:
                y, A, pid, _ = PR.load(v)
                res = y - A @ th
                if fr_ is not None:
                    P = cols[v]
                    cap = np.where(fr_['lmax'] > 0, fr_['lmax'], np.inf)
                    D = SL.whiten_ids(P, np.diff(P['X'], axis=0), knot_columns(P, cap))
                    assert len(D['y']) == len(y)
                    res = res - (D['A']*fr_['a'][pid]).sum(1)
                c2 += (res**2).sum()
                n += len(res)
                m = np.isin(pid, keep[v])
                c2k += (res[m]**2).sum()
                nk += m.sum()
            cells.append(f'{k} {c2/n:.5f}/{c2k/nk:.5f}')
        log(f'  {name:30s} ' + ' | '.join(cells))

    score('current best', None)
    out = {}
    for sg in SIGS:
        f = fit(U, th, sg)
        score(f'+ per-pixel f(X), prior {sg:g}', f)
        out[f'a|{sg:g}'], out[f'lmax|{sg:g}'] = f['a'], f['lmax']
    (OUT/f'pixel_level_shape{SUF}.txt').write_text('\n'.join(lines) + '\n')
    np.savez(OUT/f'pixel_level_shape{SUF}.npz', **out)


if __name__ == '__main__':
    main()
