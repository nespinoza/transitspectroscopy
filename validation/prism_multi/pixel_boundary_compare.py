"""Are the fitted boundary strengths / pixel responses the same when measured with the light in other rows?

pixel_boundary_fit.py: per-boundary (charge conserving) and per-pixel terms learned at the usual trace position fit
the usual position (-70..80 %) but make TOI-4010 / WASP-19 b / WASP-103 worse. Direct test, no prediction: with the
shared law held at the current best theta, fit
  delta_b  (row and column boundaries, prior 0.3) and d_p (response u, u^2, prior 0.03)
separately from (U) visits at the usual position (trace centre within 0.25 rows of the median), split into two
halves of visits U1 / U2 (the repeatability at the same geometry), and from (O) the off-centre visits (centre more
than 0.8 rows away: TOI-4010 x3, WASP-19 b, WASP-103 x3, ...). Correlations over boundaries / pixels that the data
constrain in both (information > 3 x prior). A property of the detector gives r(U, O) ~ r(U1, U2); an effect of how
the light falls gives r(U, O) ~ 0 (or negative).
  PRISM_ARCHIVE=1 python prism_multi/pixel_boundary_compare.py     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/pixel_boundary_compare.{txt,npz}
"""
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

import fill_onset as FO
import flow_law as FL
import joint_depletion as JD
import pixel_boundary_fit as PB
import pixel_response_fit as PR
import residual_maps as RM

S = 2
SIG_B, SIG_D = 0.3, 0.03
OUT = Path('runs/prism_multi/diff')


def centre(F):
    F = F.reshape(24, 512)
    colsum = F.sum(0)
    b = colsum > 0.3*colsum.max()
    prof = F[:, b].sum(1)
    pk = int(np.argmax(prof))
    sl = slice(max(pk - 3, 0), pk + 4)
    return (np.arange(24)[sl]*prof[sl]).sum()/prof[sl].sum() + 4


def fit(vs, th, use_b=True, use_d=True):
    nl = 4 + S
    gram = np.zeros((PB.NPIX, nl, nl))
    rhs = np.zeros((PB.NPIX, nl))
    c2 = n = 0
    for v in vs:
        y, A, pid, _ = PR.load(v)
        r = y - A @ th
        c2 += (r**2).sum()
        n += len(r)
        L = np.column_stack([PB.loadE(v), A[:, :S]])
        for s in range(nl):
            rhs[:, s] += np.bincount(pid, L[:, s]*r, PB.NPIX)
            for t in range(nl):
                gram[:, s, t] += np.bincount(pid, L[:, s]*L[:, t], PB.NPIX)
    s2 = c2/n
    gid = np.full((PB.NPIX, nl), -1)
    if use_b:
        gid[:, :4] = PB.BID
    if use_d:
        for s in range(S):
            gid[:, 4 + s] = PB.NB + np.arange(PB.NPIX)*S + s
    ok = gid >= 0
    nz = PB.NB + PB.NPIX*S
    ii, jj, vv = [], [], []
    for s in range(nl):
        for t in range(nl):
            m = ok[:, s] & ok[:, t] & (gram[:, s, t] != 0)
            ii.append(gid[m, s])
            jj.append(gid[m, t])
            vv.append(gram[m, s, t])
    K = sp.coo_matrix((np.concatenate(vv), (np.concatenate(ii), np.concatenate(jj))), shape=(nz, nz)).tocsr()
    ry = np.zeros(nz)
    for s in range(nl):
        np.add.at(ry, gid[ok[:, s], s], rhs[ok[:, s], s])
    diag = np.asarray(K.diagonal())
    idx = np.nonzero(diag > 0)[0]
    lam = np.where(idx < PB.NB, s2/SIG_B**2, s2/SIG_D**2)
    z = np.zeros(nz)
    z[idx] = spl.splu((K[idx][:, idx] + sp.diags(lam)).tocsc()).solve(ry[idx])
    info = np.zeros(nz)
    info[idx] = diag[idx]/lam
    return z, info


def corr(a, b, m):
    return (np.corrcoef(a[m], b[m])[0, 1], int(m.sum())) if m.sum() >= 20 else (np.nan, int(m.sum()))


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375',)
    FL.validity = FO.validity_filled
    FL.LFILL = 50e3
    vf = FL.visit_files()
    th = RM.theta()
    cen = {v: centre(PR.load(v)[3][0]) for v in vf}
    med = np.median(list(cen.values()))
    held = [v for v in vf if v.startswith(JD.HELD)]
    U = sorted(v for v in vf if abs(cen[v] - med) < 0.25 and v not in held)
    O = sorted(v for v in vf if abs(cen[v] - med) > 0.8)
    rng = np.random.default_rng(1)
    perm = rng.permutation(U)
    U1, U2 = sorted(perm[::2]), sorted(perm[1::2])
    lines = [f'median trace centre {med:.2f}; usual-position visits {len(U)} (halves {len(U1)} / {len(U2)}); '
             f'off-centre visits {len(O)}: ' + ', '.join(f'{v} {cen[v]:.2f}' for v in O),
             'shared law fixed at the current best theta; correlations over parameters with information > 3 x prior '
             'in both fits']
    out = {}
    pairs = []
    for i in range(5):                                                 # 8-visit usual-position subsets: same size as O
        p = rng.permutation(U)
        pairs.append((sorted(p[:len(O)]), sorted(p[len(O):2*len(O)])))
    for lab, ub, ud in (('boundaries only', True, False), ('response only', False, True)):
        res = {k: fit(vs, th, ub, ud) for k, vs in (('U', U), ('U1', U1), ('U2', U2), ('O', O))}
        sub = [(fit(a, th, ub, ud), fit(b, th, ub, ud)) for a, b in pairs]
        lines.append(f'\n== {lab}: r(U1, U2) halves of the usual visits | r(Ua, Ub) two {len(O)}-visit usual subsets '
                     f'(mean of {len(pairs)} draws) | r(U, O) usual vs off-centre | r(Ua, O)')
        groups = []
        if ub:
            groups += [('row boundaries', slice(0, PB.NPIX)), ('column boundaries', slice(PB.NPIX, PB.NB))]
        if ud:
            groups += [('response u', slice(PB.NB, None, S)), ('response u^2', slice(PB.NB + 1, None, S))]
        for gname, sl in groups:
            for thr in (3, 10, 30):
                zs = {k: r[0][sl] for k, r in res.items()}
                inf = {k: r[1][sl] for k, r in res.items()}
                a, na = corr(zs['U1'], zs['U2'], (inf['U1'] > thr) & (inf['U2'] > thr))
                b, nb = corr(zs['U'], zs['O'], (inf['U'] > thr) & (inf['O'] > thr))
                rs, ns, ro = [], [], []
                for (za, ia), (zb, ib) in sub:
                    c, nc = corr(za[sl], zb[sl], (ia[sl] > thr) & (ib[sl] > thr))
                    rs.append(c)
                    ns.append(nc)
                    ro.append(corr(za[sl], zs['O'], (ia[sl] > thr) & (inf['O'] > thr))[0])
                lines.append(f'  {gname:18s} info > {thr:2d}: r(U1,U2) {a:+.3f} ({na:5d})  r(Ua,Ub) {np.nanmean(rs):+.3f} '
                             f'({int(np.mean(ns)):5d})  r(U,O) {b:+.3f} ({nb:5d})  r(Ua,O) {np.nanmean(ro):+.3f}')
                print(lines[-1], flush=True)
        for k, r in res.items():
            out[f'{lab}|{k}|z'], out[f'{lab}|{k}|info'] = r
    (OUT/'pixel_boundary_compare.txt').write_text('\n'.join(lines) + '\n')
    np.savez(OUT/'pixel_boundary_compare.npz', **out)
    print('\n'.join(lines[:2]))


if __name__ == '__main__':
    main()
