"""Refit our response curve with group differences up to a higher ceiling (the validity level LFILL: a group
difference is used while every pixel within 6 rows / 1 column of it is below LFILL). Base 38 kDN; here 45 and 50.
Model: our global curve (3 or 4 powers of u) + wells + coupling 1 and 2 rows (joint_light_share.BASE), fitted without
TRAPPIST-1 and WASP-39. The curves go to transit_test_nearfill.py.
  python prism_multi/curve_ceiling.py   (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/curve_ceiling.txt, .npz
"""
import numpy as np

import crds_compare as CC
import flow_law as FL
import joint_depletion as JD
import joint_light_share as LS
import joint_shared_law as SL

OUT = CC.OUT
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def main():
    vf = FL.visit_files()
    vis = sorted(vf)
    istr = [v for v in vis if not v.startswith(JD.HELD)]
    iste = [v for v in vis if v.startswith(JD.HELD)]
    saved = {}
    grid = np.array([10, 20, 30, 38, 45, 50, 55])*1e3
    log(f'{"ceiling":>8s} {"curve":>8s} {"n train":>9s} {"chi2/n":>8s} {"held-out":>9s}   Q/X - 1 (%) at '
        + ' '.join(f'{x/1e3:.0f}' for x in grid) + ' kDN')
    for lf in (38e3, 45e3, 50e3):
        FL.LFILL = lf
        data = {v: CC.design(JD.prepare(v, vf)) for v in vis}
        Gtr, ntr = SL.gsum([data[v] for v in istr])
        Gte, nte = SL.gsum([data[v] for v in iste])
        for nc in (3, 4):
            cols = SL.C_CUR[:nc] + [c for c in LS.BASE if c not in SL.C_CUR]
            T = SL.T_of(CC.NP, cols)
            q, c2 = SL.fitG(Gtr, T, np.zeros(CC.NP))
            th = T @ q
            log(f'{lf/1e3:8.0f} {nc:8d} {ntr:9d} {c2/ntr:8.5f} {SL.chiG(Gte, nte, th):9.5f}   '
                + ' '.join(f'{SL.curve(th[SL.C_CUR], x)*100:+6.2f}' for x in grid))
            saved[f'{lf:.0f}_{nc}'] = th[SL.C_CUR]
        del data
    np.savez(OUT/'curve_ceiling.npz', **saved)
    (OUT/'curve_ceiling.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
