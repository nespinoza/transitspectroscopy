"""Charge reaching two rows from a full pixel: the faint pixels 2 rows off the peak gain charge faster over the ramp
than any nearest-edge model predicts (gdiff_newmodels_*.png). Added to the profile-edge model R2 (wells + coupling):
  reach n     a row edge also moves with the wells n rows behind it (the field of a fuller pixel reaches past its
              own edge): s = H(u_q) - H(u_p) + sum_n w_n [H(u_{q+n}) - H(u_{p-n})], free per power (m 1-3)
  coupling 2  each pixel hands g(u_p) F_p to the pixels 2 rows away (m 1-2), as the 1-row coupling
Row-edge light from the trace profile throughout. Same data, validity, noise, held-out split as joint_profile_edges.py.
  python prism_multi/joint_reach.py   (from validation/)
Output: runs/prism_multi/diff/joint_reach.txt, .npz
"""
from pathlib import Path

import numpy as np

import depletion_model as DM
import flow_law as FL
import joint_depletion as JD
import joint_profile_edges as PE
import joint_shared_law as SL

OUT = Path('runs/prism_multi/diff')
SC = 6e4
lines = []
NB = SL.NP
C_K1 = list(range(NB, NB + 3))                                        # reach n = 1, m 1-3
C_K2 = list(range(NB + 3, NB + 6))                                    # reach n = 2
C_I2 = list(range(NB + 6, NB + 8))                                    # coupling 2 rows, m 1-2
NP = NB + 8


def extra_columns(P, X):
    edge, _, _, ppm = P['profile']
    Ip = np.where(np.isfinite(edge), edge, ppm)[None]
    Im = FL.shift(Ip, -1, 0)
    u = 0.5*(X[1:] + X[:-1])/SC
    cols = []
    for n in (1, 2):
        for m in (1, 2, 3):
            um = u**m
            sp = FL.shift(um, 1 + n, 0) - FL.shift(um, -n, 0)          # move of p's + edge into q
            sm = FL.shift(sp, -1, 0)
            cols.append(Ip*sp - Im*sm)
    I2 = {}
    for m in (1, 2):
        g = u**m*P['F'][None]
        I2[m] = FL.shift(g, 2, 0) + FL.shift(g, -2, 0) - 2*g
    return cols + [I2[1], I2[2]]


def design(P):
    dX, cols = PE.columns(P, 'profile')
    cols = cols + extra_columns(P, P['X'])
    D = SL.whiten_ids(P, dX, cols)
    B = np.column_stack([D['y'], D['A']])
    D['G'] = B.T @ B
    D['n'] = len(D['y'])
    return D


def main():
    vf = FL.visit_files()
    vis = sorted(vf)
    SL.lines = lines
    data = {}
    for v in vis:
        data[v] = design(JD.prepare(v, vf))
        print(v, data[v]['n'], flush=True)
    istr = [v for v in vis if not v.startswith(JD.HELD)]
    iste = [v for v in vis if v.startswith(JD.HELD)]
    Gall, nall = SL.gsum([data[v] for v in vis])
    Gtr, _ = SL.gsum([data[v] for v in istr])
    Gte, nte = SL.gsum([data[v] for v in iste])
    base = SL.C_CUR[:3] + SL.C_WR[:3] + SL.C_IR + SL.C_IC
    sets = {'R2 profile (base)': base,
            '+ reach 1': base + C_K1,
            '+ reach 1, 2': base + C_K1 + C_K2,
            '+ coupling 2 rows': base + C_I2,
            '+ reach 1 + coupling 2 rows': base + C_K1 + C_I2,
            '+ reach 1, 2 + coupling 2 rows': base + C_K1 + C_K2 + C_I2}
    SL.log(f'{"model":44s} {"npar":>4s} {"chi2/n":>8s} {"held-out":>9s}   curve % 5/10/20/30 kDN')
    TH = {}
    for name, cols in sets.items():
        th = SL.evaluate(name, Gall, nall, Gtr, Gte, nte, SL.T_of(NP, cols), np.zeros(NP))
        TH[name] = th
        txt = 'H_rows ' + ' '.join(f'{SL.hpoly(th[SL.C_WR[:3]], x):+.4f}' for x in SL.UU)
        for lab, cc in (('reach1', C_K1), ('reach2', C_K2)):
            if cc[0] in cols:
                txt += f'; {lab} ' + ' '.join(f'{SL.hpoly(th[cc], x):+.4f}' for x in SL.UU)
        if C_I2[0] in cols:
            txt += '; coupling 2 rows % ' + ' '.join(f'{SL.hpoly(th[C_I2], x)*100:+.3f}' for x in SL.UU)
        txt += '; coupling 1 row % ' + ' '.join(f'{SL.hpoly(th[SL.C_IR], x)*100:+.3f}' for x in SL.UU)
        SL.log('      ' + txt + '  (5/10/20/30/38 kDN)')
    # per-pixel response on the best of these
    hs = {n: SL.chiG(Gte, nte, SL.T_of(NP, c) @ SL.fitG(Gtr, SL.T_of(NP, c), np.zeros(NP))[0]) for n, c in sets.items()}
    best = min(hs, key=hs.get)
    SL.log(f'\nper-pixel response (prior 0.2) on the base and on the best by held-out ({best}):')
    PP = {}
    for name in dict.fromkeys(['R2 profile (base)', best]):
        cols = sets[name]
        r = SL.per_pixel(data, vis, istr, iste, SL.T_of(NP, cols), cols, 0.2, name)
        PP[name] = r
    np.savez(OUT/'joint_reach.npz', **{f'th_{i}': t for i, t in enumerate(TH.values())}, names=np.array(list(TH)),
             best=best, **{f'pix_q_{i}': SL.T_of(NP, sets[n]) @ r['q'] for i, (n, r) in enumerate(PP.items())},
             **{f'pix_d_{i}': r['d'] for i, r in enumerate(PP.values())}, pix_names=np.array(list(PP)))
    (OUT/'joint_reach.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
