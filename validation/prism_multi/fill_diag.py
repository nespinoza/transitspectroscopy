"""Where does the pixel-level model fail between 38 and 50 kDN?

The model fitted below 38 kDN (crds_compare.py 'all_ours': common curve + wells + coupling 1/2 rows), with each
pixel's rate profiled on its group differences valid at 38 kDN, predicts the group differences that become valid
only when the ceiling is raised to 50 kDN. Misfit (model - data, DN and in sigma of the median ramp) broken down by
the pixel's own level, the brightest level within reach (6 rows / 1 column), its row from the column peak, and
target.
  python prism_multi/fill_diag.py   (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/fill_diag.txt, .npz
"""
import numpy as np

import crds_compare as CC
import flow_law as FL
import joint_depletion as JD

OUT = CC.OUT
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def nbmax_of(X, reach):
    m = X.copy()
    for dr in range(-reach, reach + 1):
        for dc in (-1, 0, 1):
            m = np.maximum(m, FL.shift(X, dr, dc))
    return m


def main():
    vf = FL.visit_files()
    vis = sorted(vf)
    th = np.load(OUT/'crds_compare.npz')['all_ours']
    rec = []
    for vi, v in enumerate(vis):
        FL.LFILL = 50e3
        P = JD.prepare(v, vf)
        ok50 = P['ok'].copy()
        FL.LFILL = 38e3
        ok38, _ = FL.validity(P['X'], JD.REACH)
        ok38 &= P['sel'][None]
        new = ok50 & ~ok38 & (ok38.sum(0) >= 2)[None]
        if new.sum() == 0:
            continue
        _, nint = FL.levels(v, vf)
        dX, cols = CC.raw_columns(P)
        pred, F = CC.predict(dX, cols, ok38, th)
        X = P['X']
        Xe = X[1:]
        nb = nbmax_of(X, JD.REACH)[1:]
        nb1 = nbmax_of(X, 1)[1:]
        pk = np.argmax(np.where((np.arange(24) >= 6)[:, None], X[1] - X[0], 0), axis=0)
        drow = np.arange(24)[:, None] - pk[None]
        sig = np.sqrt((np.maximum(F, 0) + 2*JD.RN**2)/nint)*1.2533
        k, r, c = np.where(new)
        rec.append(np.column_stack([np.full(len(k), vi), k, r, c, Xe[k, r, c], nb[k, r, c], nb1[k, r, c],
                                    drow[r, c], F[r, c], (pred - dX)[k, r, c], sig[r, c]]))
        print(v, new.sum(), flush=True)
    R = np.concatenate(rec)
    vi, k, r, c, Xe, nb, nb1, drow, F, res, sig = R.T
    z2 = (res/sig)**2
    fr = res/np.maximum(F, 1)
    log(f'{len(R)} new group differences (valid at 50 kDN, not at 38); total chi2 (sigma units) {z2.sum():.3g}\n')

    def table(name, key, edges, fmt):
        log(f'by {name}:  bin  n  share of chi2  median (model-data)/F %  median |res|/sigma')
        idx = np.digitize(key, edges)
        for i in range(1, len(edges)):
            m = idx == i
            if m.sum() < 5:
                continue
            log(f'   {fmt(edges[i - 1], edges[i]):>14s} {m.sum():6d} {z2[m].sum()/z2.sum()*100:6.1f}%  '
                f'{np.median(fr[m])*100:+7.2f}  {np.median(np.abs(res[m])/sig[m]):7.1f}')
        log()
    kd = lambda a, b: f'{a/1e3:.0f}-{b/1e3:.0f} kDN'                  # noqa: E731
    table('own level at end of the group difference', Xe, np.array([0, 10, 20, 30, 38, 42, 46, 50, 60])*1e3, kd)
    table('brightest level within 6 rows / 1 col', nb, np.array([38, 40, 42, 44, 46, 48, 50, 60])*1e3, kd)
    table('brightest level of the 8 nearest neighbours + self', nb1, np.array([0, 20, 30, 38, 42, 46, 50, 60])*1e3, kd)
    table('row from the column peak', drow, np.arange(-7.5, 8.5, 1), lambda a, b: f'{a + 0.5:+.0f}')
    log('by target:')
    for i, v in enumerate(vis):
        m = vi == i
        if m.sum():
            log(f'   {v:22s} {m.sum():6d} {z2[m].sum()/z2.sum()*100:6.1f}%  {np.median(fr[m])*100:+7.2f}  '
                f'{np.median(np.abs(res[m])/sig[m]):7.1f}')
    np.savez(OUT/'fill_diag.npz', R=R, vis=np.array(vis))
    (OUT/'fill_diag.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
