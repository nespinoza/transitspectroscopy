"""Is the per-pixel response a property of the pixel, or of how the light falls on it?

The per-pixel curve scales (1 + d_p) repeat between disjoint halves of the targets but cross-predict unevenly and
correlate with the pixel's share of its column's light. Every target sits at almost the same trace position, so
'fixed to the detector' and 'fixed by the light' are hard to separate; the light share still differs between
targets (spectrum, PSF width with wavelength, centroid 14.6-15.0). Here the curve scale gets global terms in
  share     s = F_p / (column light, rows 10-25): g (b1 s + b2 s^2)
  position  delta = row - trace centre (profile fit): g (b3 delta + b4 delta^2)
(g = the pixel's curve column with the base curve shape), with and without the per-pixel d_p (prior 0.2).
Base: profile row-edge light, wells + coupling + 2-row coupling (joint_reach.py, held-out 0.00246).
Scores: the usual held-out (TRAPPIST-1 + WASP-39) and the cross-prediction between target halves A and B
(split_pixel_scales.py). If the share/position terms carry the effect, the d_p shrink, lose their link to the light,
and the A->B prediction stops getting worse when d_p are added.
  python prism_multi/joint_light_share.py   (from validation/)
Output: runs/prism_multi/diff/joint_light_share.txt, .npz
"""
from pathlib import Path

import numpy as np

import flow_law as FL
import joint_depletion as JD
import joint_profile_edges as PE
import joint_reach as JR
import joint_shared_law as SL

OUT = Path('runs/prism_multi/diff')
lines = []
NB = JR.NP
C_SH = [NB, NB + 1]
C_PO = [NB + 2, NB + 3]
NP = NB + 4
BASE = SL.C_CUR[:3] + SL.C_WR[:3] + SL.C_IR + SL.C_IC + JR.C_I2


def design(P, c_curve):
    dX, cols = PE.columns(P, 'profile')
    cols = cols + JR.extra_columns(P, P['X'])
    g = sum(c*cols[i] for c, i in zip(c_curve, SL.C_CUR[:3]))
    F = P['F']
    s = F/np.maximum(F[6:22].sum(0, keepdims=True), 1)
    par = P['profile'][2]
    r = np.arange(F.shape[0])[:, None]
    cen0 = (np.maximum(F[6:22], 0)*r[6:22]).sum(0)/np.maximum(np.maximum(F[6:22], 0).sum(0), 1)
    cen = np.where(np.isfinite(par[:, 0]), par[:, 0], cen0)
    dl = r - cen[None]
    cols = cols + [g*s[None], g*s[None]**2, g*dl[None], g*dl[None]**2]
    D = SL.whiten_ids(P, dX, cols)
    B = np.column_stack([D['y'], D['A']])
    D['G'] = B.T @ B
    D['n'] = len(D['y'])
    D['share'] = s
    return D


def main():
    vf = FL.visit_files()
    vis = sorted(vf)
    SL.lines = lines
    c_curve = np.load(OUT/'gdiff_newmodels_fit.npz')['i2_all'][SL.C_CUR[:3]]
    data = {}
    for v in vis:
        data[v] = design(JD.prepare(v, vf), c_curve)
        print(v, flush=True)
    istr = [v for v in vis if not v.startswith(JD.HELD)]
    iste = [v for v in vis if v.startswith(JD.HELD)]
    z = np.load(OUT/'split_pixel_scales.npz')
    A, B = list(z['A']), list(z['B'])
    splits = {'held-out': (istr, iste), 'A->B': (A, B), 'B->A': (B, A)}
    sets = {'base (profile + coupling 1, 2 rows)': BASE, '+ share': BASE + C_SH, '+ position': BASE + C_PO,
            '+ share + position': BASE + C_SH + C_PO}
    SL.log('global models: chi2/n of the prediction for each split (fit on the first set, scored on the second)')
    SL.log(f'{"model":44s} {"npar":>4s}  ' + '  '.join(f'{k:>9s}' for k in splits))
    for name, cols in sets.items():
        T = SL.T_of(NP, cols)
        sc = []
        for tr, te in splits.values():
            q, _ = SL.fitG(SL.gsum([data[v] for v in tr])[0], T, np.zeros(NP))
            Gte, nte = SL.gsum([data[v] for v in te])
            sc.append(SL.chiG(Gte, nte, T @ q))
        th = T @ SL.fitG(SL.gsum([data[v] for v in vis])[0], T, np.zeros(NP))[0]
        SL.log(f'{name:44s} {len(cols):4d}  ' + '  '.join(f'{x:9.5f}' for x in sc)
               + ('   share b1, b2 = %+.3f %+.3f' % tuple(th[C_SH]) if C_SH[0] in cols else '')
               + ('   position b3, b4 = %+.4f %+.4f' % tuple(th[C_PO]) if C_PO[0] in cols else ''))
    SL.log('\nwith per-pixel response d_p (prior 0.2): prediction chi2/n per split, d_p from the training set')
    res = {}
    for name in ('base (profile + coupling 1, 2 rows)', '+ share', '+ share + position'):
        cols = sets[name]
        T = SL.T_of(NP, cols)
        sc, ds = [], {}
        for key, (tr, te) in splits.items():
            r = SL.per_pixel(data, tr, tr, te, T, cols, 0.2, f'{name} | {key}')
            sc.append(r['chi_te'])
            ds[key] = r['d']
        SL.log(f'  => {name:40s} ' + '  '.join(f'{k} {x:.5f}' for k, x in zip(splits, sc)))
        dA, dB = ds['A->B'], ds['B->A']
        m = (np.abs(dA) > 0.1) & (np.abs(dB) > 0.1)
        dtr = ds['held-out'].reshape(24, 512)
        big = np.abs(dtr) > 0.1
        cs = [np.corrcoef(dtr[big & (data[v]['share'] > 0.02)], data[v]['share'][big & (data[v]['share'] > 0.02)])[0, 1]
              for v in vis]
        SL.log(f'     d_p: |d|>0.1 in {big.sum()} px (training set of held-out split); halves A/B agree r = '
               f'{np.corrcoef(dA[m], dB[m])[0, 1]:+.2f} on {m.sum()} px; corr(d_p, share) median {np.median(cs):+.2f}')
        res[name] = ds
    np.savez(OUT/'joint_light_share.npz', **{f'{i}_{k.replace("->", "to")}': d for i, ds in enumerate(res.values()) for k, d in ds.items()},
             names=np.array(list(res)))
    (OUT/'joint_light_share.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
