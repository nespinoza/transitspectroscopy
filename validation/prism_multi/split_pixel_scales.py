"""Are the per-pixel response scales a property of the pixel? Fit them (profile row edges, R2 model, prior 0.2) on
two disjoint halves of the targets and compare pixel by pixel; also each half predicting the other.
  python prism_multi/split_pixel_scales.py   (from validation/)
Output: runs/prism_multi/diff/split_pixel_scales.txt, .npz
"""
from pathlib import Path

import numpy as np

import flow_law as FL
import joint_depletion as JD
import joint_profile_edges as PE
import joint_shared_law as SL

OUT = Path('runs/prism_multi/diff')
lines = []


def main():
    vf = FL.visit_files()
    vis = sorted(vf)
    SL.lines = lines
    data, light = {}, {}
    for v in vis:
        P = JD.prepare(v, vf)
        data[v] = PE.design(P, 'profile')
        light[v] = P['F']
        print(v, flush=True)
    # halves: alternate the target list (all TRAPPIST-1 visits on one side, WASP-39 on the other)
    t1 = [v for v in vis if v.startswith('trappist1')]
    rest = [v for v in vis if v not in t1]
    A = t1 + rest[1::2]
    B = rest[0::2]
    if 'wasp39' in A:
        A.remove('wasp39')
        B.append('wasp39')
    SL.log(f'half A: {A}\nhalf B: {B}')
    cols = SL.C_CUR[:3] + SL.C_WR[:3] + SL.C_IR + SL.C_IC
    T = SL.T_of(SL.NP, cols)
    res = {}
    for name, tr, te in (('A', A, B), ('B', B, A)):
        out = SL.per_pixel(data, tr, tr, te, T, cols, 0.2, f'fit on {name}, held-out on other')
        res[name] = out
        Gtr, _ = SL.gsum([data[v] for v in tr])
        Gte, nte = SL.gsum([data[v] for v in te])
        q, _ = SL.fitG(Gtr, T, np.zeros(SL.NP))
        SL.log(f'      same model without per-pixel scales: held-out {SL.chiG(Gte, nte, T @ q):.5f}')
    dA, dB = res['A']['d'], res['B']['d']
    aA, aB = res['A']['a'], res['B']['a']
    for thr in (0.05, 0.1, 0.2):
        m = (np.abs(dA) > thr) & (np.abs(dB) > thr)
        if m.sum() > 10:
            SL.log(f'  pixels with |d| > {thr} in both halves: {m.sum():4d}; corr(d_A, d_B) {np.corrcoef(dA[m], dB[m])[0, 1]:+.3f}; '
                   f'same sign {np.mean(np.sign(dA[m]) == np.sign(dB[m])):.2f}')
    # weight by information: pixels constrained in both (a large relative to the prior)
    for q in (50, 80, 95):
        m = (aA > np.percentile(aA[aA > 0], q)) & (aB > np.percentile(aB[aB > 0], q))
        if m.sum() > 10:
            SL.log(f'  pixels in the top {100 - q}% of information in both halves: {m.sum():4d}; '
                   f'corr(d_A, d_B) {np.corrcoef(dA[m], dB[m])[0, 1]:+.3f}')
    np.savez(OUT/'split_pixel_scales.npz', dA=dA, dB=dB, aA=aA, aB=aB, A=np.array(A), B=np.array(B))
    (OUT/'split_pixel_scales.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
