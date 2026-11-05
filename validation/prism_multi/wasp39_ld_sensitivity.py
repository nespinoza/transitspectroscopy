"""How far would limb darkening have to move to close the 2.8-4 um gap? From the u1, u2 posteriors of each
bin: slope of depth on u1 + u2 along the posterior, the shift needed for +300 ppm, and the q1 that implies.
Run from validation/. Appends to runs/wasp39/juliet/ld_compare.txt.
"""
from pathlib import Path

import numpy as np

OUT = Path('runs/wasp39/juliet')
c = np.load(OUT/'lc_prism.npz')['centres']
lines = ['\ndepth against limb darkening along the u1, u2 posteriors, PRISM bins (ppm per unit)']
for lo, hi, gap in ((2.8, 3.2, 180), (3.2, 3.6, 300), (3.6, 4.0, 140)):
    rows = []
    for i in np.nonzero((c >= lo) & (c < hi))[0]:
        p = np.load(OUT/f'post_prism_{i}_u.npz')
        d, u1, u2 = 1e6*p['p_p1']**2, p['u1_JW'], p['u2_JW']
        s = u1 + u2
        slope = np.polyfit(s, d, 1)[0]
        cf = np.linalg.lstsq(np.c_[np.ones_like(d), u1 - u1.mean(), u2 - u2.mean()], d, rcond=None)[0]
        rows.append((slope, np.std(s), np.median(s), np.corrcoef(s, d)[0, 1], cf[1], cf[2]))
    r = np.median(np.array(rows), axis=0)
    need = gap/r[0]
    lines.append(f'  {lo:.1f}-{hi:.1f} um: slope on u1+u2 {r[0]:+.0f}, r {r[3]:+.2f}; u1+u2 {r[2]:.3f} +- {r[1]:.3f}; '
                 f'partial slopes u1 {r[4]:+.0f}, u2 {r[5]:+.0f}; for +{gap} ppm u1+u2 goes to {r[2] + need:+.3f} '
                 f'({abs(need)/r[1]:.1f} sigma), q1 {max(r[2] + need, 0)**2:.3f}')
txt = '\n'.join(lines)
print(txt)
with open(OUT/'ld_compare.txt', 'a') as f:
    f.write(txt + '\n')
