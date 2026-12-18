"""Charge-conserving per-boundary sharing strength: one coefficient per pixel boundary.

pixel_signature_hf.py / pixel_flow_fit.py: the column-to-column leftover depends on the pixel and on how the light
falls across it; per-pixel terms fit the usual trace position but do not transfer to TOI-4010 / WASP-19 b. If the
cause is that each pixel boundary passes charge a little more or less easily, the right parameter belongs to the
BOUNDARY, multiplies the charge the model sends across it (set by the local light gradient, hence by the geometry),
and moves that charge between the two pixels that share it.
Flux through a boundary, from the model's own flow terms (theta of the current best model, residual_maps):
  R_p = net inflow into p from the row-direction terms (row-edge wells, coupling 1 and 2 rows, onset rows, row drift)
  flux r -> r+1 through the boundary above row r:  F_(r+1/2) = - sum_(r' <= r) R_(r')   (exact for any exchange
  along the detector column; the same along rows with the column-direction terms)
Model: flux_b -> (1 + delta_b) flux_b: pixel below loses delta_b F_b, pixel above gains it (columns: left / right).
Optionally plus each pixel's own response deviation d_p (u, u^2). Gaussian priors; the shared theta, all delta_b and
d_p are solved jointly (sparse Schur complement). Per-visit columns are built once (JD.prepare) and cached.
Training without TOI-4010 / WASP-19 b (and WASP-103, held-out visits): those are scored out of sample.
  PRISM_ARCHIVE=1 python prism_multi/pixel_boundary_fit.py     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/pixel_boundary_fit.{txt,npz}; columns cached in runs/prism_multi/diff/robust/bnd_screen/
"""
import re
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

import direction_test as DT
import fill_onset as FO
import flow_law as FL
import joint_depletion as JD
import joint_reach as JR
import joint_shared_law as SL
import pixel_response_fit as PR
import residual_maps as RM
import robust_fit as RF

NY, NX = 24, 512
NPIX = NY*NX
NB = 2*NPIX                                       # row boundaries r*512 + c (r <-> r+1), column boundaries NPIX + ...
ROWF = SL.C_WR[:3] + SL.C_IR + JR.C_I2 + FO.C_OR + DT.D_ROW
COLF = SL.C_IC + FO.C_OC + DT.D_COL
BDIR = Path('runs/prism_multi/diff/robust/bnd_screen')
OUT = Path('runs/prism_multi/diff')
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def boundary_ids():
    r, c = np.divmod(np.arange(NPIX), NX)
    up = np.where(r < NY - 1, r*NX + c, -1)
    dn = np.where(r > 0, (r - 1)*NX + c, -1)
    rt = np.where(c < NX - 1, NPIX + r*NX + c, -1)
    lf = np.where(c > 0, NPIX + r*NX + c - 1, -1)
    return np.stack([up, dn, rt, lf], 1)                               # (NPIX, 4)


BID = boundary_ids()


def build(vf, th0):
    BDIR.mkdir(parents=True, exist_ok=True)
    cons = []
    for i, v in enumerate(sorted(vf)):
        f = BDIR/f'{v}.npz'
        if f.exists():
            continue
        P = JD.prepare(v, vf)
        dX, cols = FO.raw_columns(P)
        cols = cols + DT.drift_columns(P['X'], P['F'])
        R = sum(th0[j]*cols[j] for j in ROWF)
        C = sum(th0[j]*cols[j] for j in COLF)
        lit = P['sel'].any(0)
        if lit.any():
            cons.append((np.abs(R.sum(1))[:, lit].sum()/np.maximum(np.abs(R)[:, :, lit].sum(), 1e-30),
                         np.abs(C.sum(2)).sum()/np.maximum(np.abs(C).sum(), 1e-30)))
        Fr = -np.cumsum(R, axis=1)                                     # flux r -> r+1 at index r
        Fc = -np.cumsum(C, axis=2)                                     # flux c -> c+1 at index c
        gup = -Fr
        gup[:, -1] = 0
        gdn = np.zeros_like(Fr)
        gdn[:, 1:] = Fr[:, :-1]
        grt = -Fc
        grt[:, :, -1] = 0
        glf = np.zeros_like(Fc)
        glf[:, :, 1:] = Fc[:, :, :-1]
        D = SL.whiten_ids(P, dX, [gup, gdn, grt, glf])
        np.savez(f, E=D['A'].astype(np.float32), pid=D['pid'].astype(np.int32), y=D['y'].astype(np.float32))
        if i % 10 == 0:
            print(f'  built {i + 1}/{len(vf)} {v}' + (f'; non-conservation row {cons[-1][0]:.3f} col {cons[-1][1]:.3f}'
                                                       if cons else ''), flush=True)
    return cons


ECACHE = {}


def loadE(v):
    if v not in ECACHE:
        z = np.load(BDIR/f'{v}.npz')
        y0 = PR.load(v)[0]
        assert len(z['y']) == len(y0) and np.allclose(z['y'], y0, rtol=1e-4, atol=1e-3), v
        ECACHE[v] = z['E']
    return ECACHE[v].astype(float)


def accumulate(train, drop, S):
    """Global sparse normal equations over z = [delta_b (NB), d_(p,s) (NPIX x S)], plus cross terms with A."""
    nl = 4 + S
    G, n = 0, 0
    loc_gram = np.zeros((NPIX, nl, nl))
    loc_A = np.zeros((NPIX, nl, DT.NP))
    loc_y = np.zeros((NPIX, nl))
    for v in train:
        y, A, pid, _ = PR.load(v)
        E = loadE(v)
        k = ~np.isin(pid, drop.get(v, np.zeros(0, int)))
        y, A, pid, E = y[k], A[k], pid[k], E[k]
        B = np.column_stack([y, A])
        G = G + B.T @ B
        n += len(y)
        L = np.column_stack([E, A[:, :S]]) if S else E
        for s in range(nl):
            loc_y[:, s] += np.bincount(pid, L[:, s]*y, NPIX)
            for t in range(s, nl):
                loc_gram[:, s, t] += np.bincount(pid, L[:, s]*L[:, t], NPIX)
            for j in range(DT.NP):
                loc_A[:, s, j] += np.bincount(pid, L[:, s]*A[:, j], NPIX)
    iu = np.triu_indices(nl, 1)
    loc_gram[:, iu[1], iu[0]] = loc_gram[:, iu[0], iu[1]]
    # global ids of each pixel's local unknowns
    gid = np.full((NPIX, nl), -1)
    gid[:, :4] = BID
    for s in range(S):
        gid[:, 4 + s] = NB + np.arange(NPIX)*S + s
    return dict(G=G, n=n, gram=loc_gram, A=loc_A, y=loc_y, gid=gid, S=S)


def solve(acc, T, sig_b, sig_d, s2, use_rows=True, use_cols=True):
    S = acc['S']
    nz = NB + NPIX*S
    gid = acc['gid'].copy()
    if not use_rows:
        gid[:, :2] = -1
    if not use_cols:
        gid[:, 2:4] = -1
    ok = gid >= 0
    # sparse gram
    ii, jj, vv = [], [], []
    nl = gid.shape[1]
    for s in range(nl):
        for t in range(nl):
            m = ok[:, s] & ok[:, t] & (acc['gram'][:, s, t] != 0)
            ii.append(gid[m, s])
            jj.append(gid[m, t])
            vv.append(acc['gram'][m, s, t])
    K = sp.coo_matrix((np.concatenate(vv), (np.concatenate(ii), np.concatenate(jj))), shape=(nz, nz)).tocsr()
    active = np.zeros(nz, bool)
    active[np.unique(gid[ok])] = True
    active &= np.asarray(K.diagonal()) > 0
    idx = np.nonzero(active)[0]
    lam = np.where(idx < NB, s2/sig_b**2, s2/max(sig_d, 1e-12)**2)
    K = K[idx][:, idx] + sp.diags(lam)
    # cross terms with theta columns and rhs
    CA = np.zeros((nz, DT.NP))
    ry = np.zeros(nz)
    for s in range(nl):
        m = ok[:, s]
        np.add.at(CA, gid[m, s], acc['A'][m, s])
        np.add.at(ry, gid[m, s], acc['y'][m, s])
    CT = CA[idx] @ T
    ry = ry[idx]
    lu = spl.splu(K.tocsc())
    KiCT = lu.solve(CT)
    Kiy = lu.solve(ry)
    G = acc['G']
    M = T.T @ G[1:, 1:] @ T - CT.T @ KiCT
    vq = T.T @ G[1:, 0] - CT.T @ Kiy
    q = np.linalg.solve(M, vq)
    z = np.zeros(nz)
    z[idx] = Kiy - KiCT @ q
    return T @ q, z


def resid(v, th, z, S, use_rows=True, use_cols=True):
    y, A, pid, _ = PR.load(v)
    E = loadE(v)
    res = y - A @ th
    bid = BID[pid]
    for s in range(4):
        if (s < 2 and not use_rows) or (s >= 2 and not use_cols):
            continue
        m = bid[:, s] >= 0
        res[m] -= E[m, s]*z[bid[m, s]]
    for s in range(S):
        res -= A[:, s]*z[NB + pid*S + s]
    return res, pid


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375',)
    FL.validity = FO.validity_filled
    FL.LFILL = 50e3
    vf = FL.visit_files()
    th0 = RM.theta()
    cons = build(vf, th0)
    if cons:
        c = np.array(cons)
        log(f'non-conservation of the flow terms (|sum| / sum |.|): rows median {np.median(c[:, 0]):.4f} '
            f'max {c[:, 0].max():.4f}; columns median {np.median(c[:, 1]):.4f} max {c[:, 1].max():.4f}')
    new = lambda v: bool(re.search(r'_\d{5}o\d{3}e', v))                         # noqa: E731
    held = [v for v in vf if v.startswith(JD.HELD)]
    W103 = [v for v in vf if v.startswith('wasp103')]
    TOI = [v for v in vf if v.startswith('toi4010')]
    train = [v for v in vf if v not in held and v not in W103 and v not in TOI + ['wasp19b']]
    SCS = {'H1 T1': [v for v in held if not new(v) and v.startswith('trappist1')], 'WASP-39': ['wasp39'],
           'H2': [v for v in held if new(v)], 'WASP-103': W103, 'TOI-4010': TOI, 'WASP-19 b': ['wasp19b']}
    allv = sorted(set(sum(SCS.values(), [])))
    M2 = SL.C_CUR[:4] + FO.FLOW + FO.C_OR + FO.C_OC + DT.D_ROW + DT.D_COL
    T = SL.T_of(DT.NP, M2)
    thr0, drop = PR.thresholds(th0, train)
    keep = {}
    for v in allv:
        u, _, rs, Fu = RF.pixel_scores(*PR.load(v)[:3], PR.load(v)[3], th0)
        keep[v] = u[~thr0.bad(rs, Fu)]
    log(f'train {len(train)} visits (no TOI-4010 / WASP-19 b / WASP-103 / held-out); chi2/n all pixels / pixels kept '
        f'by the current best clip')
    out = {}

    def row(name, th, z, S, ur=True, uc=True):
        cells = []
        for k, vs in SCS.items():
            c2 = n = c2k = nk = 0
            for v in vs:
                res, pid = resid(v, th, z, S, ur, uc)
                c2 += (res**2).sum()
                n += len(res)
                m = np.isin(pid, keep[v])
                c2k += (res[m]**2).sum()
                nk += m.sum()
            cells.append(f'{k} {c2/n:.5f}/{c2k/nk:.5f}')
            out[f'{name}|{k}'] = np.array([c2/n, c2k/nk])
        log(f'{name:46s} ' + ' | '.join(cells))

    for S in (0, 2):
        print(f'accumulating S = {S}', flush=True)
        acc = accumulate(train, drop, S)
        th_b = T @ np.linalg.solve(T.T @ acc['G'][1:, 1:] @ T, T.T @ acc['G'][1:, 0])
        s2 = SL.chiG(acc['G'], acc['n'], th_b)
        if S == 0:
            row('baseline (refit, this training set)', th_b, np.zeros(NB), 0)
            for sg in (0.1, 0.3, 1.0):
                th, z = solve(acc, T, sg, 0, s2, True, False)
                row(f'row boundaries, sigma {sg:g}', th, z, 0, True, False)
                th, z = solve(acc, T, sg, 0, s2)
                row(f'row + column boundaries, sigma {sg:g}', th, z, 0)
                zb = z[:NB][z[:NB] != 0]
                log(f'    rms delta over {len(zb)} active boundaries {np.sqrt(np.mean(zb**2)):.3f}')
                out[f'z|b{sg:g}'] = z
                out[f'theta|b{sg:g}'] = th
        else:
            for sg in (0.3, 1.0):
                th, z = solve(acc, T, sg, 0.03, s2)
                row(f'boundaries ({sg:g}) + response u,u2 (0.03)', th, z, S)
            th, z = solve(acc, T, 1e-6, 0.03, s2, False, False)
            row('response u,u2 only (0.03)', th, z, S, False, False)
    (OUT/'pixel_boundary_fit.txt').write_text('\n'.join(lines) + '\n')
    np.savez(OUT/'pixel_boundary_fit.npz', **out)


if __name__ == '__main__':
    main()
