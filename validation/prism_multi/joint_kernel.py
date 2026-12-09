"""Collecting surface with wells whose fields reach beyond the nearest edge (depletion_model.kernel_terms).

An edge between two pixels moves away from the fuller one by H(u) differences of the two pixels and, with weights
w_{n,l}, of the pixels behind (n rows/columns on) and beside (l) them. Fits, on the same data, validity, noise and
scores as joint_depletion.py:
  K-free  every (direction, n, l, power m) coefficient free (24 + curve)
  K-sep   one well law H(u) (m 1-3) times kernel weights w_{dir,n,l} (rows (0,0) fixed to 1): the physical form,
          fitted by alternating least squares
  K-sep-rows  as K-sep with no column-edge terms
Also the singular values of the K-free coefficient matrix ((dir, n, l) x m): one dominant value = separable.
  python prism_multi/joint_kernel.py   (from validation/)
Output: runs/prism_multi/diff/joint_kernel.txt, .npz
"""
from pathlib import Path

import numpy as np

import depletion_model as DM
import flow_law as FL
import joint_depletion as JD

OUT = Path('runs/prism_multi/diff')
NC, M = 3, 3
KEYS = [(d, n, l) for d in ('rows', 'cols') for n, l in DM.KERNEL]
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def design(P):
    X, F = P['X'], P['F']
    dX = np.diff(X, axis=0)
    dT = np.diff(np.stack([X*(X/JD.SC)**(n + 1) for n in range(NC)]), axis=1)
    Z = DM.kernel_terms(X, F, M)
    cols = [-dT[n] for n in range(NC)] + [Z[k + (m,)] for k in KEYS for m in range(1, M + 1)]
    return JD.whiten(P, dX, cols)


def col(k, m):
    return NC + KEYS.index(k)*M + (m - 1)


def T_given_a(a, keys, NP):
    """Columns: curve, then one per kernel weight (rows (0,0) first, fixed to 1 -> moved into the offset)."""
    T = np.zeros((NP, NC + len(keys)))
    T[:NC, :NC] = np.eye(NC)
    for j, k in enumerate(keys):
        for m in range(1, M + 1):
            T[col(k, m), NC + j] = a[m - 1]
    return T


def T_given_w(w, keys, NP):
    T = np.zeros((NP, NC + M))
    T[:NC, :NC] = np.eye(NC)
    for j, k in enumerate(keys):
        for m in range(1, M + 1):
            T[col(k, m), NC + m - 1] = w[j]
    return T


def sep_fit(Ds, keys, NP, iters=30):
    """ALS for H (a) and kernel weights (w, w[0] = 1)."""
    a = np.array([0.03, 0.05, 0.06])
    w = np.r_[1.0, np.zeros(len(keys) - 1)]
    for _ in range(iters):
        q = JD.fit(Ds, T_given_a(a, keys, NP))
        w = q[NC:]
        a = a*w[0]
        w = w/w[0]
        q = JD.fit(Ds, T_given_w(w, keys, NP))
        a = q[NC:]
    return a, w, T_given_w(w, keys, NP)


def main():
    vf = FL.visit_files()
    vis = sorted(vf)
    data = {}
    for v in vis:
        data[v] = design(JD.prepare(v, vf))
        print(v, len(data[v]['y']), flush=True)
    Ds = [data[v] for v in vis]
    tr = [data[v] for v in vis if not v.startswith(JD.HELD)]
    te = [data[v] for v in vis if v.startswith(JD.HELD)]
    NP = Ds[0]['A'].shape[1]
    JD.lines = lines
    log('wells whose fields reach beyond the nearest edge; same data and scores as joint_depletion.txt')
    log('reference: M1 old law held-out 0.00343; nearest wells (edge light, m 1-3) 0.00323; empirical 27-term 0.00261')
    log(f'\n{"model":34s} {"npar":>4s} {"chi2/n":>8s} {"held-out":>9s}   curve % 5/10/20/30 kDN   bend peak/1off/2-3off')
    near = [col(('rows', 0, 0), m) for m in range(1, M + 1)] + [col(('cols', 0, 0), m) for m in range(1, M + 1)]
    JD.report('K: nearest only (check)', Ds, tr, te, JD.Tsel(list(range(NC)) + near, NP))
    q = JD.report('K-free (24)', Ds, tr, te, JD.Tsel(list(range(NP)), NP))
    C = q[NC:].reshape(len(KEYS), M)
    sv = np.linalg.svd(C/np.abs(C).max(), compute_uv=False)
    log('  K-free singular values of the (direction, n, l) x m coefficient matrix: ' + ' '.join(f'{x:.3f}' for x in sv))
    for k in KEYS:
        log(f'    {k[0]:4s} n={k[1]} l={k[2]}: ' + ' '.join(f'{x:+.4f}' for x in C[KEYS.index(k)]))
    out = {'free': q}
    for name, keys in (('K-sep', KEYS), ('K-sep-rows', [k for k in KEYS if k[0] == 'rows'])):
        a, w, T = sep_fit(Ds, keys, NP)
        a_t, w_t, T_t = sep_fit(tr, keys, NP)
        qq = JD.fit(Ds, T)
        qt = JD.fit(tr, T_t)
        npar = NC + M + len(keys) - 1                                  # curve + H + free kernel weights
        log(f'{name:34s} {npar:4d} {JD.chi(Ds, T, qq):8.5f} {JD.chi(te, T_t, qt):9.5f}   '
            + ' '.join(f'{JD.Qrel(qq[:NC], x)*100:+5.2f}' for x in JD.GRID) + '   ' + JD.bend(Ds, T, qq))
        log(f'  H(u) = {a.round(4).tolist()} (edge move in px); H at 5/10/20/30/38 kDN: '
            + ' '.join(f'{sum(c*x**(i + 1) for i, c in enumerate(a)):+.4f}' for x in np.array([5, 10, 20, 30, 38])/60))
        log('  kernel weights: ' + ', '.join(f'{k[0]} n={k[1]} l={k[2]}: {x:+.3f}' for k, x in zip(keys, w)))
        out[name] = dict(a=a, w=w, keys=[' | '.join(map(str, k)) for k in keys], q=qq)
    np.savez(OUT/'joint_kernel.npz', q_free=out['free'], a_sep=out['K-sep']['a'], w_sep=out['K-sep']['w'],
             q_sep=out['K-sep']['q'], keys=np.array(out['K-sep']['keys']),
             a_rows=out['K-sep-rows']['a'], w_rows=out['K-sep-rows']['w'], q_rows=out['K-sep-rows']['q'])
    (OUT/'joint_kernel.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
