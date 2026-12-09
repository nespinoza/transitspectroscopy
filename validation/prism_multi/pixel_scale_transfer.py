"""Where does a per-pixel curve scale fitted on one half of the targets fail on the other? For the base model
(joint_light_share.py base) fitted with d_p on half A, the change in each pixel's chi2 on half B from adding d_p,
grouped by how the pixel's level ranges compare (highest level reached in B over highest in A), by row from the
peak, and by |d_p|. Same the other way (B -> A).
  python prism_multi/pixel_scale_transfer.py   (from validation/)
Output: runs/prism_multi/diff/pixel_scale_transfer.txt
"""
from pathlib import Path

import numpy as np

import flow_law as FL
import joint_depletion as JD
import joint_light_share as LS
import joint_shared_law as SL

OUT = Path('runs/prism_multi/diff')
lines = []
NPIX = 24*512


def main():
    vf = FL.visit_files()
    vis = sorted(vf)
    SL.lines = lines
    c_curve = np.load(OUT/'gdiff_newmodels_fit.npz')['i2_all'][SL.C_CUR[:3]]
    data, top, dist = {}, {}, {}
    for v in vis:
        P = JD.prepare(v, vf)
        data[v] = LS.design(P, c_curve)
        n = P['ok'].sum(0)
        top[v] = np.where(n > 0, np.take_along_axis(P['X'][1:], np.maximum(n - 1, 0)[None], 0)[0], 0).ravel()
        g1 = P['X'][1] - P['X'][0]
        dist[v] = (np.arange(24)[:, None] - np.argmax(np.where(np.arange(24)[:, None] >= 6, g1, 0)
                                                     * (np.arange(24)[:, None] <= 21), 0)[None]).ravel()
        print(v, flush=True)
    z = np.load(OUT/'split_pixel_scales.npz')
    halves = {'A': list(z['A']), 'B': list(z['B'])}
    cols = LS.BASE
    T = SL.T_of(LS.NP, cols)
    for a, b in (('A', 'B'), ('B', 'A')):
        tr, te = halves[a], halves[b]
        r = SL.per_pixel(data, tr, tr, te, T, cols, 0.2, f'fit {a} -> {b}')
        th, d = T @ r['q'], r['d']
        th0 = T @ SL.fitG(SL.gsum([data[v] for v in tr])[0], T, np.zeros(LS.NP))[0]
        dchi = np.zeros(NPIX)
        tmax_tr = np.max([top[v] for v in tr], 0)
        tmax_te = np.max([top[v] for v in te], 0)
        for v in te:
            D = data[v]
            g = D['A'][:, SL.C_CUR] @ th[SL.C_CUR]
            r1 = D['y'] - D['A'] @ th - d[D['pid']]*g
            r0 = D['y'] - D['A'] @ th0
            dchi += np.bincount(D['pid'], r1**2 - r0**2, NPIX)
        tot = dchi.sum()
        SL.log(f'\n{a} -> {b}: total chi2 change from d_p (with d_p minus without, both with their own globals) '
               f'{tot:+.3e}; pixels with |d_p| > 0.1: {(np.abs(d) > 0.1).sum()}')
        ratio = tmax_te/np.maximum(tmax_tr, 1)
        m = np.abs(d) > 0.05
        for lo, hi in ((0, 0.5), (0.5, 0.8), (0.8, 1.25), (1.25, 2), (2, 1e9)):
            mm = m & (ratio >= lo) & (ratio < hi) & (tmax_te > 0)
            SL.log(f'   level reached in {b} / in {a} {lo:4.2f}-{hi:5.2f}: {mm.sum():4d} px, chi2 change '
                   f'{dchi[mm].sum():+.3e} ({dchi[mm].sum()/tot*100 if tot else 0:+.0f}% of total)')
        dmed = np.round(np.median(np.stack([dist[v] for v in te]), 0)).astype(int)
        for k in range(-3, 4):
            mm = m & (dmed == k)
            SL.log(f'   row {k:+d} from peak: {mm.sum():4d} px, chi2 change {dchi[mm].sum():+.3e}')
        for lo, hi in ((0.05, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 9)):
            mm = (np.abs(d) >= lo) & (np.abs(d) < hi)
            SL.log(f'   |d_p| {lo:.2f}-{hi:.2f}: {mm.sum():4d} px, chi2 change {dchi[mm].sum():+.3e}')
        worst = np.argsort(dchi)[::-1][:8]
        SL.log('   worst pixels (row, col, d_p, top level train/test kDN, chi2 change): '
               + '; '.join(f'({p // 512 + 4},{p % 512},{d[p]:+.2f},{tmax_tr[p]/1e3:.0f}/{tmax_te[p]/1e3:.0f},{dchi[p]:+.1e})'
                           for p in worst))
    (OUT/'pixel_scale_transfer.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
