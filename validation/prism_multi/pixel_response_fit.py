"""Can each pixel's own response deviation, learned from the training visits, do better on the central pixels?

pixel_signature.py: what the current model leaves in the bright core is a detector-pixel property (the per-pixel d
maps of 27 TRAPPIST-1 visits agree at r ~ 0.86, also with WASP-39, WASP-6, HATS-72, Teegarden at the same pixels;
they change sign from column to column, unlike the smooth sub-pixel position of the trace).
Model: current best (drift model M2) + per pixel p, on S fixed shapes of the response,
   Q_p(X) = common curve + sum_s d_(p,s) u^s,   column -d(X u^s), s = 1..S (S <= 6)
with a Gaussian prior d ~ N(0, sigma^2) (in units of the column coefficient; pixels without training light -> 0).
Exact joint solution (shared theta and all d_p) by eliminating the per-pixel blocks (Schur complement).
Training sets: 'all' = all non-held visits without WASP-103 (as robust_fit / residual_maps); 'no TRAPPIST-1' = the
same without any TRAPPIST-1 visit (does a per-pixel curve learned on other stars predict TRAPPIST-1?).
Outlier pixels in training: dropped as the current best clipped fit drops them (10 sigma, from its theta).
Coverage rule (prediction): a pixel's own curve is only used where the visit stays within the level its training
light reached (target level, capped at the 50 kDN ceiling, <= train max + MARGIN); otherwise d_p = 0 (common curve).
(A first version without it: WASP-103 chi2 x 6, all from 154 pixels > 10 kDN above their training maximum.)
Scores: chi2/n of whitened group differences, (a) all pixels, (b) the pixels kept by the current best model's
10 sigma clip (the same pixel set for every model). H1, H2, WASP-103 are out of sample; * = in training ('all').
  PRISM_ARCHIVE=1 python prism_multi/pixel_response_fit.py     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/pixel_response_fit.{txt,npz}
"""
import re
from pathlib import Path

import numpy as np

import direction_test as DT
import fill_onset as FO
import flow_law as FL
import joint_depletion as JD
import joint_shared_law as SL
import residual_maps as RM
import robust_fit as RF

TAG = 'screen'
NPIX = 24*512
SH = [0, 1, 2, 3, 4, 5]                           # A columns -d(X u^s), s = 1..6
CONFIGS = [(s, sg) for s in (2, 3, 4, 6) for sg in (0.01, 0.03, 0.1, 0.3)]
MARGIN = 2e3
OUT = Path('runs/prism_multi/diff')
MEM = {}
BASE = 'current best (no per-pixel)'


def load(v):
    if v not in MEM:
        z = np.load(RF.cache_dir(TAG)/f'{v}.npz')
        MEM[v] = (z['y'], z['A'], z['pid'], np.stack([z['F'], z['L']]))
    y, A, pid, FL_ = MEM[v]
    return y.astype(float), A.astype(float), pid, FL_


def thresholds(th, train):
    sc = {v: RF.pixel_scores(*load(v)[:3], load(v)[3], th) for v in train}
    thr = RF.Thresholds(np.concatenate([s[2] for s in sc.values()]), np.concatenate([s[3] for s in sc.values()], 1))
    return thr, {v: s[0][thr.bad(s[2], s[3])] for v, s in sc.items()}


def accumulate(train, drop):
    S = len(SH)
    G = 0
    n = 0
    a = np.zeros((NPIX, S, S))
    r = np.zeros((NPIX, S))
    b = np.zeros((NPIX, S, DT.NP))
    lmax = np.zeros(NPIX)
    for v in train:
        y, A, pid, FL_ = load(v)
        k = ~np.isin(pid, drop.get(v, np.zeros(0, int)))
        y, A, pid = y[k], A[k], pid[k]
        u = np.unique(pid)
        lmax[u] = np.maximum(lmax[u], np.minimum(FL_[1][u], FL.LFILL))
        B = np.column_stack([y, A])
        G = G + B.T @ B
        n += len(y)
        g = A[:, SH]
        for s in range(S):
            r[:, s] += np.bincount(pid, g[:, s]*y, NPIX)
            for t in range(S):
                a[:, s, t] += np.bincount(pid, g[:, s]*g[:, t], NPIX)
            for j in range(DT.NP):
                b[:, s, j] += np.bincount(pid, g[:, s]*A[:, j], NPIX)
    return dict(G=G, n=n, a=a, r=r, b=b, lmax=lmax)


def solve(acc, T, S, sig, s2):
    """theta = T q and d (NPIX x S) minimising chi2 + sum d^2 s2/sig^2 (S = 0: no per-pixel terms)."""
    G, a, r, b = acc['G'], acc['a'], acc['r'], acc['b']
    GAA, GAy = G[1:, 1:], G[1:, 0]
    M = T.T @ GAA @ T
    v = T.T @ GAy
    if S == 0:
        q = np.linalg.solve(M, v)
        return T @ q, np.zeros((NPIX, 0))
    W = np.linalg.inv(a[:, :S, :S] + (s2/sig**2)*np.eye(S)[None])
    bT = b[:, :S] @ T                                                 # NPIX x S x nq
    M = M - np.einsum('psk,pst,ptl->kl', bT, W, bT)
    v = v - np.einsum('psk,pst,pt->k', bT, W, r[:, :S])
    q = np.linalg.solve(M, v)
    d = np.einsum('pst,pt->ps', W, r[:, :S] - bT @ q)
    return T @ q, d


def resid(v, th, d, lmax=None):
    y, A, pid, FL_ = load(v)
    res = y - A @ th
    if d.shape[1]:
        use = np.ones(NPIX, bool) if lmax is None else np.minimum(FL_[1], FL.LFILL) <= lmax + MARGIN
        res = res - (A[:, SH[:d.shape[1]]]*(d*use[:, None])[pid]).sum(1)
    return res, pid, FL_


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375',)
    FL.validity = FO.validity_filled
    FL.LFILL = 50e3
    vf = FL.visit_files()
    new = lambda v: bool(re.search(r'_\d{5}o\d{3}e', v))                         # noqa: E731
    held = [v for v in vf if v.startswith(JD.HELD)]
    W103 = [v for v in vf if v.startswith('wasp103')]
    train = [v for v in vf if v not in held and v not in W103]
    TRS = {'all': train, 'no TRAPPIST-1': [v for v in train if not v.startswith('trappist1')]}
    SCS = {'H1 T1': [v for v in held if not new(v) and v.startswith('trappist1')], 'WASP-39': ['wasp39'],
           'H2': [v for v in held if new(v)], 'WASP-103': W103,
           'TOI-4010*': [v for v in vf if v.startswith('toi4010')], 'WASP-19 b*': ['wasp19b'],
           'train T1*': [v for v in train if v.startswith('trappist1')]}
    allv = sorted(set(sum(SCS.values(), [])))
    M2 = SL.C_CUR[:4] + FO.FLOW + FO.C_OR + FO.C_OC + DT.D_ROW + DT.D_COL
    T = SL.T_of(DT.NP, M2)
    th0 = RM.theta()
    thr0, drop = thresholds(th0, train)
    # fixed scoring pixel set: kept by the current best model's clip
    keep = {}
    for v in allv:
        u, _, rs, Fu = RF.pixel_scores(*load(v)[:3], load(v)[3], th0)
        keep[v] = u[~thr0.bad(rs, Fu)]
    lines = [f'training: all = {len(TRS["all"])} visits, no TRAPPIST-1 = {len(TRS["no TRAPPIST-1"])}; coverage margin '
             f'{MARGIN/1e3:g} kDN; scores chi2/n all pixels / pixels kept by the current best clip; * = in training (all)']
    out = {}
    for tname, tr in TRS.items():
        print(f'== {tname}: accumulating', flush=True)
        acc = accumulate(tr, drop)
        th_b, _ = solve(acc, T, 0, 1, 1)
        s2 = SL.chiG(acc['G'], acc['n'], th_b)
        fits = {BASE: (th_b, np.zeros((NPIX, 0)))}
        for S, sg in CONFIGS:
            fits[f'+ per-pixel u^1..{S}, sigma {sg:g}'] = solve(acc, T, S, sg, s2)
        lines.append(f'\n== train: {tname} (training chi2/n {s2:.5f}); pixels with training light '
                     f'{(acc["lmax"] > 0).sum()}')
        for name, (th, d) in fits.items():
            for gate in ((False, True) if name != BASE else (False,)):
                cells = []
                for k, vs in SCS.items():
                    c2 = n = c2k = nk = 0
                    for v in vs:
                        res, pid, _ = resid(v, th, d, acc['lmax'] if gate else None)
                        c2 += (res**2).sum()
                        n += len(res)
                        m = np.isin(pid, keep[v])
                        c2k += (res[m]**2).sum()
                        nk += m.sum()
                    cells.append(f'{k} {c2/n:.5f}/{c2k/nk:.5f}')
                    out[f'{tname}|{name}|{gate}|{k}'] = np.array([c2/n, c2k/nk])
                lab = name + (' [coverage rule]' if gate else '')
                lines.append(f'{lab:52s} ' + ' | '.join(cells))
                print(lines[-1], flush=True)
            if tname == 'all':
                out[f'theta|{name}'], out[f'd|{name}'] = th, d
        if tname == 'all':
            out['lmax'] = acc['lmax']
    (OUT/'pixel_response_fit.txt').write_text('\n'.join(lines) + '\n')
    np.savez(OUT/'pixel_response_fit.npz', **out)


if __name__ == '__main__':
    main()
