"""Which charge-flow law? One response curve plus conserving flow between neighbours, fitted on every pixel of every
target (as joint_migration_explore.py, eta = 1), with richer flow laws (flow_law.py):
  shapes   D(u_p, u_q): u_p^m - u_q^m for m up to 4, and the cross shape u_p u_q (u_p - u_q);
  weights  the pair's mean light, or the light on the fuller pixel (the charge being deflected);
  reach    neighbours 1, 2, 3 rows, 1 column, diagonal;
  tau      optionally a common fractional term per group-difference index (a timing effect, not a flow), tau_k F_p.
GLS with the group-difference covariance (V = F/g + 2 s^2, -s^2 between neighbouring differences), the pixel light
profiled. Group differences are used while the +-REACH row, +-1 column neighbourhood is below LFILL (REACH = 6: no pixel close
to a full one).
Scores: chi2/n on all; held-out chi2/n (fit without TRAPPIST-1 and WASP-39, test on them); the curve; and the
left-over bend of long ramps: the rate-weighted quadratic (Legendre P2 over the valid group differences) of the fractional
residual of pixels with >= 8 valid group differences, by rows from the column peak (1e-4).
  python prism_multi/joint_flow_law.py   (from validation/)
Output: runs/prism_multi/diff/joint_flow_law.txt, .npz (coefficients of each law)
"""
import os
from pathlib import Path

import numpy as np

import flow_law as FL

OUT = Path('runs/prism_multi/diff')
SC, NC, LFILL = 6e4, 3, 38e3
FIT_ROWS = np.arange(3, 21)                                            # rows 7-24 of the 4-27 array (3-row reach)
GRID = np.array([1, 2, 5, 10, 20, 30])*1e3
REACH = int(os.environ.get('JM_REACH', '6'))
GAIN, RN = 1.0, 7.0
HELD = ('trappist1_1331', 'trappist1_9256o013', 'wasp39', 'trappist1_01201o112', 'trappist1_01981o053',
        'trappist1_02589o007', 'trappist1_06456o003', 'trappist1_09256o010')   # = joint_depletion.HELD
KMAX = 40
TERMS = [(d, s, w) for d in FL.OFFS for s in FL.SHAPES for w in FL.WEIGHTS]
NT = len(TERMS)
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def Qrel(c, x):
    return sum(cn*(x/SC)**(n + 1) for n, cn in enumerate(c))


def design(X, lo, hi):
    ng = X.shape[0]
    dX = np.diff(X, axis=0)
    dT = np.diff(np.stack([X*(X/SC)**(n + 1) for n in range(NC)]), axis=1)
    ok, Fobs = FL.validity(X, REACH)
    sel = np.zeros(X.shape[1:], bool)
    sel[FIT_ROWS[0]:FIT_ROWS[-1] + 1, max(lo, 1):min(hi, 510) + 1] = True
    for a in (-1, 0, 1):
        sel[:, np.clip(FL.HOT + a, 0, 511)] = False
    sel &= (Fobs > 20) & (ok.sum(0) >= 2)
    ok &= sel[None]
    nk = ok.sum(0)
    Z = FL.flow_terms(X, Fobs)
    tau = np.zeros((KMAX,) + dX.shape)
    for j in range(1, min(ng - 1, KMAX)):
        tau[j, j] = Fobs
    cols = [-dT[n] for n in range(NC)] + [Z[t] for t in TERMS] + list(tau[1:])
    del Z
    raw = np.stack([dX] + cols, -1).astype(np.float64)                 # (ng-1, nr, nc, 1+P)
    del cols
    yw, Aw = [], []
    for n in np.unique(nk[sel]):
        m = sel & (nk == n)
        V = np.moveaxis(raw[:n][:, m], 0, 1)
        lam = np.maximum(Fobs[m], 0)/GAIN
        S = np.zeros((m.sum(), n, n))
        i = np.arange(n)
        S[:, i, i] = lam[:, None] + 2*RN**2
        S[:, i[:-1], i[1:]] = S[:, i[1:], i[:-1]] = -RN**2
        L = np.linalg.cholesky(S)
        U = np.linalg.solve(L, V)
        o = np.linalg.solve(L, np.ones((m.sum(), n, 1)))
        U = U - o*((o*U).sum(1, keepdims=True)/(o*o).sum(1, keepdims=True))
        yw.append(U[..., 0].ravel())
        Aw.append(U[..., 1:].reshape(-1, U.shape[-1] - 1).astype(np.float32))
    # long-ramp pixels, unwhitened, for the bend score
    lr = sel & (nk >= 8)
    g1 = X[1] - X[0]
    dist = np.abs(np.arange(X.shape[1])[:, None] - np.argmax(g1, axis=0)[None])
    long = None
    if lr.any():
        V = raw[:, lr]                                                 # (ng-1, npix, 1+P)
        okl = ok[:, lr]
        long = dict(V=V.astype(np.float32), ok=okl, F=Fobs[lr], dist=dist[lr])
    return dict(y=np.concatenate(yw), A=np.concatenate(Aw), long=long)


def colmap(spec):
    """Column indices into A for a law: curve + chosen flow terms (+ tau)."""
    idx = list(range(NC))
    idx += [NC + TERMS.index(t) for t in spec['terms']]
    if spec.get('tau'):
        idx += list(range(NC + NT, NC + NT + KMAX - 1))
    return np.array(idx)


def normal(Ds, idx):
    AtA = sum(d['A'][:, idx].astype(np.float64).T @ d['A'][:, idx].astype(np.float64) for d in Ds)
    Atb = sum(d['A'][:, idx].astype(np.float64).T @ d['y'] for d in Ds)
    return AtA, Atb


def solve(AtA, Atb):
    # tau columns are empty beyond the longest ramp: tiny ridge keeps the system regular
    return np.linalg.solve(AtA + 1e-9*np.eye(len(AtA))*np.trace(AtA)/len(AtA), Atb)


def chi(Ds, idx, p):
    c = sum(((d['y'] - d['A'][:, idx] @ p)**2).sum() for d in Ds)
    return c, sum(len(d['y']) for d in Ds)


def bend(Ds, idx, p):
    """Rate-weighted Legendre-P2 coefficient of the fractional residual over valid group differences, by distance class."""
    acc = {c: [0.0, 0.0] for c in ('peak', '1 off', '2-3 off')}
    for d in Ds:
        L = d['long']
        if L is None:
            continue
        V, ok, F = L['V'], L['ok'], L['F']
        r = V[..., 0] - V[..., 1:][..., idx] @ p                     # (ng-1, npix), data minus model, + const
        k = np.arange(V.shape[0])[:, None].astype(float)
        n = ok.sum(0)
        kmin = np.where(ok, k, 1e9).min(0)
        kmax = np.where(ok, k, -1).max(0)
        x = np.where(ok, 2*(k - kmin)/np.maximum(kmax - kmin, 1) - 1, 0)
        P2 = np.where(ok, 0.5*(3*x**2 - 1), 0)
        P1 = np.where(ok, x, 0)
        B = np.stack([ok.astype(float), P1, P2], -1)                  # (ng-1, npix, 3)
        BtB = np.einsum('kpi,kpj->pij', B, B)
        Btr = np.einsum('kpi,kp->pi', B, np.where(ok, r, 0))
        coef = np.linalg.solve(BtB + 1e-9*np.eye(3), Btr[..., None])[..., 0]
        c2 = coef[:, 2]/np.maximum(F, 1)
        for cls, m in (('peak', L['dist'] == 0), ('1 off', L['dist'] == 1),
                       ('2-3 off', (L['dist'] >= 2) & (L['dist'] <= 3))):
            acc[cls][0] += (c2[m]*F[m]).sum()
            acc[cls][1] += F[m].sum()
    return {c: a/max(b, 1)*1e4 for c, (a, b) in acc.items()}


P = ('p1', 'p2')
LAWS = {
    'M1 (old: 1,2 rows, col, diag; m 1-2; mean)': dict(terms=[(d, s, 'mean') for d in ('1 row', '2 rows', '1 col', 'diag') for s in P]),
    '+ m3': dict(terms=[(d, s, 'mean') for d in ('1 row', '2 rows', '1 col', 'diag') for s in P + ('p3',)]),
    '+ m3, m4': dict(terms=[(d, s, 'mean') for d in ('1 row', '2 rows', '1 col', 'diag') for s in P + ('p3', 'p4')]),
    '+ cross': dict(terms=[(d, s, 'mean') for d in ('1 row', '2 rows', '1 col', 'diag') for s in P + ('x21',)]),
    'sender weight, m 1-2': dict(terms=[(d, s, 'send') for d in ('1 row', '2 rows', '1 col', 'diag') for s in P]),
    'sender weight, m 1-3': dict(terms=[(d, s, 'send') for d in ('1 row', '2 rows', '1 col', 'diag') for s in P + ('p3',)]),
    'both weights, m 1-3': dict(terms=[(d, s, w) for d in ('1 row', '2 rows', '1 col', 'diag') for s in P + ('p3',)
                                       for w in ('mean', 'send')]),
    '+ 3 rows, m 1-3': dict(terms=[(d, s, 'mean') for d in ('1 row', '2 rows', '3 rows', '1 col', 'diag')
                                   for s in P + ('p3',)]),
    'M1 + tau': dict(terms=[(d, s, 'mean') for d in ('1 row', '2 rows', '1 col', 'diag') for s in P], tau=True),
    '+ m3 + tau': dict(terms=[(d, s, 'mean') for d in ('1 row', '2 rows', '1 col', 'diag') for s in P + ('p3',)],
                       tau=True),
    'all shapes, both weights, 3 rows, tau': dict(terms=[t for t in TERMS if t[2] != 'none'], tau=True),
    'both weights + cross, m 1-2': dict(terms=[(d, s, w) for d in ('1 row', '2 rows', '1 col', 'diag')
                                               for s in P + ('x21',) for w in ('mean', 'send')]),
    'both weights + cross, m 1-3': dict(terms=[(d, s, w) for d in ('1 row', '2 rows', '1 col', 'diag')
                                               for s in P + ('p3', 'x21') for w in ('mean', 'send')]),
    'both weights + cross, m 1-3, 3 rows': dict(terms=[(d, s, w) for d in FL.OFFS
                                                       for s in P + ('p3', 'x21') for w in ('mean', 'send')]),
    'all shapes, both weights, 3 rows (no tau)': dict(terms=[t for t in TERMS if t[2] != 'none']),
    'leak (no light factor), m 1-2': dict(terms=[(d, s, 'none') for d in ('1 row', '2 rows', '1 col', 'diag') for s in P]),
    'leak + cross, m 1-2': dict(terms=[(d, s, 'none') for d in ('1 row', '2 rows', '1 col', 'diag')
                                       for s in P + ('x21',)]),
    'leak + mean, m 1-2': dict(terms=[(d, s, w) for d in ('1 row', '2 rows', '1 col', 'diag') for s in P
                                      for w in ('mean', 'none')]),
    'leak + mean + cross, m 1-2': dict(terms=[(d, s, w) for d in ('1 row', '2 rows', '1 col', 'diag')
                                              for s in P + ('x21',) for w in ('mean', 'none')]),
    'all three weights + cross, m 1-2': dict(terms=[(d, s, w) for d in ('1 row', '2 rows', '1 col', 'diag')
                                                    for s in P + ('x21',) for w in FL.WEIGHTS]),
}
ONLY = os.environ.get('JFL_ONLY')                                     # comma-separated law-name prefixes (env)
if ONLY:
    LAWS = {k: v for k, v in LAWS.items() if any(k.startswith(o) for o in ONLY.split(','))}

vf = FL.visit_files()
data = {}
for v in sorted(vf):
    X, nint = FL.levels(v, vf)
    lit = np.where((X[1] - X[0]).sum(0) > 300)[0]
    data[v] = design(X, max(lit.min(), 16), min(lit.max(), 500))
    print(v, len(data[v]['y']), flush=True)
vis = sorted(data)
Ds = [data[v] for v in vis]
tr = [data[v] for v in vis if not v.startswith(HELD)]
te = [data[v] for v in vis if v.startswith(HELD)]
log(f'{len(vis)} exposures, {sum(len(d["y"]) for d in Ds)} pixel group differences; group differences used while +-{REACH} rows, +-1 column '
    f'are below {LFILL/1e3:.0f} kDN; held out: {len(te)} TRAPPIST-1 + WASP-39 exposures')
log('reference, 3-column full-height boxes: Q/X - 1 = +1.31 +2.65 +5.46 +8.55 % at 5 10 20 30 kDN')
log('bend = left-over curvature (Legendre P2, 1e-4 of the rate) of pixels with >= 8 valid group differences: peak / 1 off / 2-3 off')
log(f'\n{"law":42s} {"npar":>4s} {"chi2/n":>8s} {"held-out":>9s}   curve % at 5/10/20/30 kDN   bend peak/1off/2-3off')
store = {}
for name, spec in LAWS.items():
    idx = colmap(spec)
    AtA, Atb = normal(Ds, idx)
    p = solve(AtA, Atb)
    c, n = chi(Ds, idx, p)
    AtA_t, Atb_t = normal(tr, idx)
    pt = solve(AtA_t, Atb_t)
    ct, nt = chi(te, idx, pt)
    b = bend(Ds, idx, p)
    store[name] = dict(idx=idx, p=p)
    log(f'{name:42s} {len(idx):4d} {c/n:8.5f} {ct/nt:9.5f}   '
        + ' '.join(f'{Qrel(p[:NC], x)*100:+5.2f}' for x in GRID[2:])
        + '   ' + ' / '.join(f'{b[k]:+5.1f}' for k in ('peak', '1 off', '2-3 off')))
    if spec.get('tau'):
        log('    tau_k (1e-4), k = 1..8: ' + ' '.join(f'{x*1e4:+.1f}' for x in p[NC + len(spec['terms']):][:8]))

np.savez(OUT/f'joint_flow_law{"_" + os.environ.get("JFL_TAG") if os.environ.get("JFL_TAG") else ""}.npz', laws=np.array(list(store)), terms=np.array([' | '.join(t) for t in TERMS]),
         **{f'idx_{i}': s['idx'] for i, s in enumerate(store.values())},
         **{f'p_{i}': s['p'] for i, s in enumerate(store.values())})
(OUT/f'joint_flow_law{"_" + os.environ.get("JFL_TAG") if os.environ.get("JFL_TAG") else ""}.txt').write_text('\n'.join(lines) + '\n')
