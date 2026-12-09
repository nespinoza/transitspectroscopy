"""Response curve from 3-column box sums (row-to-row charge flow cancels), fitted up to a ceiling, on every target
except TRAPPIST-1 and WASP-39 (box_transit_test.py's method on the median ramps of flow_law.levels).
Group difference k of a box is used while the brightest pixel of the box and the columns either side is below the
ceiling at the end of k. For each box the linearised group differences must be flat (equal light): the rate is
profiled per box, weights 1/F. Curves with 3 and 4 powers of u = X/6e4; ceilings 38, 45, 50, 55 kDN.
  python prism_multi/box_curve_ceiling.py   (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/box_curve_ceiling.txt, .npz
"""
import numpy as np

import flow_law as FL
import joint_depletion as JD
import transit_test_bestmodel as TB

OUT = TB.OUT
SC = 6e4
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def boxes(X):
    lit = np.where((X[1] - X[0]).sum(0) > 300)[0]
    bc = TB.box_cols(max(lit.min(), 16), min(lit.max(), 500))
    colmax = X.max(1)
    nbmax = np.maximum(np.maximum(colmax, np.roll(colmax, 1, -1)), np.roll(colmax, -1, -1))
    return bc, nbmax[:, bc].max(-1)


def normal_eq(X, bc, bmax, ceil, nc):
    T = np.stack([X] + [X*(X/SC)**(n + 1) for n in range(nc)]).sum(2)          # (1+nc, 5, 512)
    dS = np.diff(T[..., bc].sum(-1), axis=1)                                   # (1+nc, 4, B)
    ok = np.cumprod(bmax[1:] < ceil, axis=0).astype(bool)
    keep = (ok.sum(0) >= 2) & (dS[0, 0] > 20)
    dS, ok = dS[..., keep], ok[:, keep]
    nk = ok.sum(0)
    F = (dS[0]*ok).sum(0)/nk
    dm = lambda a: np.where(ok, a - (a*ok).sum(0)/nk, 0)                      # noqa: E731
    w = np.sqrt(ok/F[None])
    A = (np.stack([dm(dS[1 + n]) for n in range(nc)], -1)*w[..., None]).reshape(-1, nc)
    y = (-dm(dS[0])*w).ravel()
    return A.T @ A, A.T @ y, y @ y, ok.sum()


def main():
    vf = FL.visit_files()
    vis = sorted(vf)
    med = {}
    for v in vis:
        X, _ = FL.levels(v, vf)
        med[v] = (X,) + boxes(X)
    tr = [v for v in vis if not v.startswith(JD.HELD)]
    te = [v for v in vis if v.startswith(JD.HELD)]
    grid = np.array([10, 20, 30, 38, 45, 50, 55])*1e3
    log(f'{"ceiling":>8s} {"powers":>6s} {"n":>6s} {"chi2/n tr":>10s} {"held-out":>9s}   Q/X - 1 (%) at '
        + ' '.join(f'{x/1e3:.0f}' for x in grid) + ' kDN')
    saved = {}
    for ceil in (38e3, 45e3, 50e3, 55e3):
        for nc in (3, 4):
            eq = [normal_eq(*med[v], ceil, nc) for v in tr]
            AtA, Atb = sum(e[0] for e in eq), sum(e[1] for e in eq)
            c = np.linalg.solve(AtA, Atb)
            chi_tr = sum(e[2] - 2*c @ e[1] + c @ e[0] @ c for e in eq)/sum(e[3] for e in eq)
            et = [normal_eq(*med[v], ceil, nc) for v in te]
            chi_te = sum(e[2] - 2*c @ e[1] + c @ e[0] @ c for e in et)/sum(e[3] for e in et)
            log(f'{ceil/1e3:8.0f} {nc:6d} {sum(e[3] for e in eq):6d} {chi_tr:10.3f} {chi_te:9.3f}   '
                + ' '.join(f'{TB.curve(c, x)*100:+6.2f}' for x in grid))
            saved[f'{ceil:.0f}_{nc}'] = c
    np.savez(OUT/'box_curve_ceiling.npz', **saved)
    (OUT/'box_curve_ceiling.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
