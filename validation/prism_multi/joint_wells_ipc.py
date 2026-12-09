"""Nearest-edge wells (contrast-driven, depletion picture) together with a signal-dependent coupling of each pixel's
own signal into its neighbours (no contrast dependence; interpixel-capacitance-like), both per axis.
If the column-edge wells' unphysical sign came from such a coupling, the column wells turn physical once it is in.
Same data, validity, noise, scores as joint_depletion.py.
  python prism_multi/joint_wells_ipc.py   (from validation/)
Output: runs/prism_multi/diff/joint_wells_ipc.txt, .npz
"""
from pathlib import Path

import numpy as np

import depletion_model as DM
import flow_law as FL
import joint_depletion as JD

OUT = Path('runs/prism_multi/diff')
NC, M, MI = 3, 3, 2
WK = [(ax, m) for ax in ('rows', 'cols') for m in range(1, M + 1)]
IK = [(ax, m) for ax in ('rows', 'cols') for m in range(1, MI + 1)]
lines = []


def design(P):
    X, F = P['X'], P['F']
    dX = np.diff(X, axis=0)
    dT = np.diff(np.stack([X*(X/JD.SC)**(n + 1) for n in range(NC)]), axis=1)
    W = DM.depletion_terms(X, F, M, 'edge')
    I = DM.ipc_terms(X, F, MI)
    return JD.whiten(P, dX, [-dT[n] for n in range(NC)] + [W[k] for k in WK] + [I[k] for k in IK])


def main():
    vf = FL.visit_files()
    vis = sorted(vf)
    data = {v: design(JD.prepare(v, vf)) for v in vis}
    Ds = [data[v] for v in vis]
    tr = [data[v] for v in vis if not v.startswith(JD.HELD)]
    te = [data[v] for v in vis if v.startswith(JD.HELD)]
    NP = Ds[0]['A'].shape[1]
    JD.lines = lines
    iw = {k: NC + i for i, k in enumerate(WK)}
    ii = {k: NC + len(WK) + i for i, k in enumerate(IK)}
    cur = list(range(NC))
    JD.log(f'\n{"model":34s} {"npar":>4s} {"chi2/n":>8s} {"held-out":>9s}   curve % 5/10/20/30 kDN   bend peak/1off/2-3off')
    sets = {'wells rows+cols (check)': [iw[k] for k in WK],
            'wells rows only': [iw[k] for k in WK if k[0] == 'rows'],
            'coupling rows+cols only': [ii[k] for k in IK],
            'wells rows + coupling rows+cols': [iw[k] for k in WK if k[0] == 'rows'] + [ii[k] for k in IK],
            'wells rows+cols + coupling rows+cols': [iw[k] for k in WK] + [ii[k] for k in IK]}
    res = {}
    for name, idx in sets.items():
        q = JD.report(name, Ds, tr, te, JD.Tsel(cur + idx, NP))
        res[name] = (idx, q)
        u = np.array([5, 10, 20, 30, 38])/60
        txt = []
        for ax in ('rows', 'cols'):
            a = [q[NC + idx.index(iw[(ax, m)])] if iw[(ax, m)] in idx else 0 for m in range(1, M + 1)]
            if any(a):
                txt.append(f'well edge move H_{ax} at 5/10/20/30/38 kDN: '
                           + ' '.join(f'{sum(c*x**(i + 1) for i, c in enumerate(a)):+.4f}' for x in u) + ' px')
            b = [q[NC + idx.index(ii[(ax, m)])] if ii[(ax, m)] in idx else 0 for m in range(1, MI + 1)]
            if any(b):
                txt.append(f'coupling to each {ax[:-1]} neighbour, fraction of own signal at 5/10/20/30/38 kDN: '
                           + ' '.join(f'{sum(c*x**(i + 1) for i, c in enumerate(b))*100:+.3f}%' for x in u))
        for t in txt:
            JD.log('    ' + t)
    np.savez(OUT/'joint_wells_ipc.npz', **{f'q_{i}': r[1] for i, r in enumerate(res.values())},
             **{f'idx_{i}': np.array(r[0]) for i, r in enumerate(res.values())}, names=np.array(list(res)),
             wk=np.array([f'{a}|{m}' for a, m in WK]), ik=np.array([f'{a}|{m}' for a, m in IK]))
    (OUT/'joint_wells_ipc.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
