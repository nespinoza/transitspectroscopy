"""The collecting-surface (depletion-well) model against the flow laws, fitted on every pixel of every target.

Model (depletion_model.py): one response curve Q(X) for all pixels, plus wells whose depth falls with stored charge
by one law for all pixels; a pixel's edges move by s = H(u_q) - H(u_p) (rows) and r [H(u_q) - H(u_p)] (columns), and
the light in the moved strip changes pixel. Variants:
  W-mean   first order, light at the edge = mean of the pair         (free H_y, H_x: m 1-3)
  W-edge   first order, light at the edge from the parabolic reconstruction (free H_y, H_x: m 1-3)
  W-1shape W-edge with one shape and an aspect r = A_x/A_y (scanned)
  W-exact  W-edge, but the light integrated over the moved strip (Gauss-Newton, 3 iterations)
Compared with: M1 (old flow law) and the 27-term empirical law (joint_flow_law.py, 'both weights + cross, m 1-2').
Same data, validity (no pixel within +-6 rows of a full one), GLS noise model and scores as joint_flow_law.py.
  python prism_multi/joint_depletion.py   (from validation/)
Output: runs/prism_multi/diff/joint_depletion.txt, .npz
"""
from pathlib import Path

import numpy as np

import depletion_model as DM
import flow_law as FL

OUT = Path('runs/prism_multi/diff')
SC, NC, LFILL = 6e4, 3, 38e3
FIT_ROWS = np.arange(3, 21)
GRID = np.array([5, 10, 20, 30])*1e3
REACH, GAIN, RN = 6, 1.0, 7.0
# held-out visits (prefixes): the original TRAPPIST-1 visits and WASP-39, plus 5 of the 22 archive TRAPPIST-1 visits
# (one per program, both group counts, 2022-2025); the other 17 archive TRAPPIST-1 visits train (2026-12-11)
HELD = ('trappist1_1331', 'trappist1_9256o013', 'wasp39', 'trappist1_01201o112', 'trappist1_01981o053',
        'trappist1_02589o007', 'trappist1_06456o003', 'trappist1_09256o010')
M = 3
P2 = ('p1', 'p2')
M1_TERMS = [(d, s, 'mean') for d in ('1 row', '2 rows', '1 col', 'diag') for s in P2]
EMP_TERMS = [(d, s, w) for d in ('1 row', '2 rows', '1 col', 'diag') for s in P2 + ('x21',) for w in ('mean', 'send')]
FLOW_TERMS = M1_TERMS + [t for t in EMP_TERMS if t not in M1_TERMS]
DEP = [(ax, m, w) for w in ('mean', 'edge') for ax in ('rows', 'cols') for m in range(1, M + 1)]
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def Qrel(c, x):
    return sum(cn*(x/SC)**(n + 1) for n, cn in enumerate(c))


def prepare(v, vf):
    X, _ = FL.levels(v, vf)
    lit = np.where((X[1] - X[0]).sum(0) > 300)[0]
    lo, hi = max(lit.min(), 16), min(lit.max(), 500)
    ok, Fobs = FL.validity(X, REACH)
    sel = np.zeros(X.shape[1:], bool)
    sel[FIT_ROWS[0]:FIT_ROWS[-1] + 1, max(lo, 1):min(hi, 510) + 1] = True
    for a in (-1, 0, 1):
        sel[:, np.clip(FL.HOT + a, 0, 511)] = False
    sel &= (Fobs > 20) & (ok.sum(0) >= 2) & ~FL.dq_bad(vf[v])
    ok &= sel[None]
    return dict(X=X, ok=ok, sel=sel, F=Fobs)


def whiten(P, y, cols):
    """GLS-whitened, light-profiled y and columns for the selected pixels of one exposure."""
    ok, sel, F = P['ok'], P['sel'], P['F']
    nk = ok.sum(0)
    raw = np.stack([y] + cols, -1)
    yw, Aw = [], []
    for n in np.unique(nk[sel]):
        m = sel & (nk == n)
        V = np.moveaxis(raw[:n][:, m], 0, 1)
        S = np.zeros((m.sum(), n, n))
        i = np.arange(n)
        S[:, i, i] = np.maximum(F[m], 0)[:, None]/GAIN + 2*RN**2
        S[:, i[:-1], i[1:]] = S[:, i[1:], i[:-1]] = -RN**2
        L = np.linalg.cholesky(S)
        U = np.linalg.solve(L, V)
        o = np.linalg.solve(L, np.ones((m.sum(), n, 1)))
        U = U - o*((o*U).sum(1, keepdims=True)/(o*o).sum(1, keepdims=True))
        yw.append(U[..., 0].ravel())
        Aw.append(U[..., 1:].reshape(-1, U.shape[-1] - 1))
    lr = sel & (nk >= 8)
    g1 = P['X'][1] - P['X'][0]
    dist = np.abs(np.arange(g1.shape[0])[:, None] - np.argmax(g1, axis=0)[None])
    long = dict(V=raw[:, lr], ok=ok[:, lr], F=F[lr], dist=dist[lr]) if lr.any() else None
    return dict(y=np.concatenate(yw), A=np.concatenate(Aw), long=long)


def base_design(P):
    X, F = P['X'], P['F']
    dX = np.diff(X, axis=0)
    dT = np.diff(np.stack([X*(X/SC)**(n + 1) for n in range(NC)]), axis=1)
    Z = FL.flow_terms(X, F, set(FLOW_TERMS))
    Dz = {}
    for w in ('mean', 'edge'):
        for (ax, m), z in DM.depletion_terms(X, F, M, w).items():
            Dz[(ax, m, w)] = z
    cols = [-dT[n] for n in range(NC)] + [Z[t] for t in FLOW_TERMS] + [Dz[t] for t in DEP]
    return whiten(P, dX, cols)


def exact_design(P, a_rows, a_cols, eps=1e-3):
    """Gauss-Newton step for the exact strip integral: target dX - E(a0) + J a0, columns curve + J."""
    X, F = P['X'], P['F']
    dX = np.diff(X, axis=0)
    dT = np.diff(np.stack([X*(X/SC)**(n + 1) for n in range(NC)]), axis=1)
    E0 = DM.exact_flow(X, F, a_rows, a_cols)[0]
    J = []
    for which in ('rows', 'cols'):
        for m in range(M):
            ar, ac = np.array(a_rows, float), np.array(a_cols, float)
            (ar if which == 'rows' else ac)[m] += eps
            J.append((DM.exact_flow(X, F, ar, ac)[0] - E0)/eps)
    a0 = np.r_[a_rows, a_cols]
    y = dX - E0 + sum(j*a for j, a in zip(J, a0))
    return whiten(P, y, [-dT[n] for n in range(NC)] + J)


def fit(Ds, T):
    """T: (P_all, k) map from fitted parameters to design columns (linear combinations)."""
    AtA = sum((d['A'] @ T).T @ (d['A'] @ T) for d in Ds)
    Atb = sum((d['A'] @ T).T @ d['y'] for d in Ds)
    return np.linalg.solve(AtA, Atb)


def chi(Ds, T, q):
    return sum(((d['y'] - d['A'] @ T @ q)**2).sum() for d in Ds)/sum(len(d['y']) for d in Ds)


def bend(Ds, T, q):
    acc = {c: [0.0, 0.0] for c in ('peak', '1 off', '2-3 off')}
    for d in Ds:
        L = d['long']
        if L is None:
            continue
        V, ok, F = L['V'], L['ok'], L['F']
        r = V[..., 0] - V[..., 1:] @ (T @ q)
        k = np.arange(V.shape[0])[:, None].astype(float)
        kmin = np.where(ok, k, 1e9).min(0)
        kmax = np.where(ok, k, -1).max(0)
        x = np.where(ok, 2*(k - kmin)/np.maximum(kmax - kmin, 1) - 1, 0)
        B = np.stack([ok.astype(float), np.where(ok, x, 0), np.where(ok, 0.5*(3*x**2 - 1), 0)], -1)
        coef = np.linalg.solve(np.einsum('kpi,kpj->pij', B, B) + 1e-9*np.eye(3),
                               np.einsum('kpi,kp->pi', B, np.where(ok, r, 0))[..., None])[..., 0]
        c2 = coef[:, 2]/np.maximum(F, 1)
        for cls, m in (('peak', L['dist'] == 0), ('1 off', L['dist'] == 1),
                       ('2-3 off', (L['dist'] >= 2) & (L['dist'] <= 3))):
            acc[cls][0] += (c2[m]*F[m]).sum()
            acc[cls][1] += F[m].sum()
    return ' / '.join(f'{a/max(b, 1)*1e4:+5.1f}' for a, b in acc.values())


def Tsel(idx, P):
    T = np.zeros((P, len(idx)))
    T[idx, np.arange(len(idx))] = 1
    return T


def report(name, Ds, tr, te, T, extra=''):
    q = fit(Ds, T)
    qt = fit(tr, T)
    log(f'{name:34s} {T.shape[1]:4d} {chi(Ds, T, q):8.5f} {chi(te, T, qt):9.5f}   '
        + ' '.join(f'{Qrel(q[:NC], x)*100:+5.2f}' for x in GRID) + '   ' + bend(Ds, T, q) + extra)
    return q


def main():
    vf = FL.visit_files()
    vis = sorted(vf)
    PREP = {v: prepare(v, vf) for v in vis}
    data = {}
    for v in vis:
        data[v] = base_design(PREP[v])
        print(v, len(data[v]['y']), flush=True)
    Ds = [data[v] for v in vis]
    tr = [data[v] for v in vis if not v.startswith(HELD)]
    te = [data[v] for v in vis if v.startswith(HELD)]
    NP = Ds[0]['A'].shape[1]
    iF = {t: NC + i for i, t in enumerate(FLOW_TERMS)}
    iD = {t: NC + len(FLOW_TERMS) + i for i, t in enumerate(DEP)}
    cur = list(range(NC))
    log(f'{len(vis)} exposures, {sum(len(d["y"]) for d in Ds)} pixel group differences, validity +-{REACH} rows; '
        'held out TRAPPIST-1 + WASP-39; reference box curve +1.31 +2.65 +5.46 +8.55 % at 5/10/20/30 kDN')
    log(f'\n{"model":34s} {"npar":>4s} {"chi2/n":>8s} {"held-out":>9s}   curve % 5/10/20/30 kDN   bend peak/1off/2-3off')
    report('M1 (old flow law)', Ds, tr, te, Tsel(cur + [iF[t] for t in M1_TERMS], NP))
    report('empirical 27-term law', Ds, tr, te, Tsel(cur + [iF[t] for t in EMP_TERMS], NP))
    res = {}
    for w in ('mean', 'edge'):
        for mm in (2, 3):
            idx = cur + [iD[(ax, m, w)] for ax in ('rows', 'cols') for m in range(1, mm + 1)]
            q = report(f'wells, {w} light, m 1-{mm}', Ds, tr, te, Tsel(idx, NP))
            res[(w, mm)] = q
    # one well shape, aspect r: columns = rows-term + r cols-term
    best = None
    for r in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        T = np.zeros((NP, NC + M))
        T[:NC, :NC] = np.eye(NC)
        for m in range(1, M + 1):
            T[iD[('rows', m, 'edge')], NC + m - 1] = 1
            T[iD[('cols', m, 'edge')], NC + m - 1] = r
        q = fit(Ds, T)
        c = chi(Ds, T, q)
        if best is None or c < best[0]:
            best = (c, r, T)
        print(f'aspect r {r}: chi2/n {c:.5f}', flush=True)
    report(f'wells, one shape, aspect r={best[1]}', Ds, tr, te, best[2])
    # shapes of the fitted depth laws (edge light, m 1-3), in pixels of edge shift relative to an empty neighbour
    q = res[('edge', 3)]
    uu = np.array([5, 10, 20, 30, 38])/60
    for k, ax in enumerate(('rows', 'cols')):
        a = q[NC + 3*k:NC + 3*k + 3]
        log(f'  H_{ax}(u) coefficients {a.round(4).tolist()}; H at 5/10/20/30/38 kDN: '
            + ' '.join(f'{sum(c*x**(i + 1) for i, c in enumerate(a)):+.4f}' for x in uu) + ' px')

    # exact strip integral, Gauss-Newton from the first-order edge solution
    ar, ac = q[NC:NC + 3], q[NC + 3:NC + 6]
    for it in range(3):
        dd = {v: exact_design(PREP[v], ar, ac) for v in vis}
        De = [dd[v] for v in vis]
        T = np.eye(De[0]['A'].shape[1])
        qe = fit(De, T)
        ar, ac = qe[NC:NC + 3], qe[NC + 3:NC + 6]
        log(f'  exact iteration {it + 1}: chi2/n {chi(De, T, qe):.5f}, curve '
            + ' '.join(f'{Qrel(qe[:NC], x)*100:+5.2f}' for x in GRID) + f', H_rows {ar.round(4).tolist()}, '
            f'H_cols {ac.round(4).tolist()}')
    tre = [dd[v] for v in vis if not v.startswith(HELD)]
    tee = [dd[v] for v in vis if v.startswith(HELD)]
    report('wells, exact strip light, m 1-3', De, tre, tee, T)
    np.savez(OUT/'joint_depletion.npz', q_edge3=res[('edge', 3)], q_mean3=res[('mean', 3)], q_exact=qe,
             aspect=best[1], dep=np.array([' | '.join(map(str, t)) for t in DEP]))
    (OUT/'joint_depletion.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
