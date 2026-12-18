"""Where does the current best model's per-pixel leftover come from: light, or level reached (near fill)?

For usual-position visits (trace centre within 0.25 rows of the median) every fitted pixel's leftover is summarised as
the RMS of its whitened residuals, converted to a fraction of its light (x sqrt(F/gain + 2 RN^2)/F: whitening divides
by the per-integration noise). Visits differ in brightness and group count, so at the same light pixels reach
different levels; the table bins pixels by light F (DN/group) and level reached at the last valid group (capped at
the 50 kDN ceiling). A leftover that grows with level at fixed light comes from the high-level (near-fill) physics.
  PRISM_ARCHIVE=1 python prism_multi/leftover_vs_level.py     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/leftover_vs_level.txt
"""
from pathlib import Path

import numpy as np

import fill_onset as FO
import flow_law as FL
import joint_depletion as JD
import pixel_boundary_compare as PC
import pixel_response_fit as PR
import residual_maps as RM
import robust_fit as RF

FL.ARCH_EXCLUDE = ('vhs1256b_03375',)
FL.validity = FO.validity_filled
FL.LFILL = 50e3
vf = FL.visit_files()
th = RM.theta()
cen = {v: PC.centre(PR.load(v)[3][0]) for v in vf}
med = np.median(list(cen.values()))
U = [v for v in vf if abs(cen[v] - med) < 0.25]
FB = [300, 1000, 2000, 4000, 8000, 1e6]
LB = [0, 20e3, 30e3, 36e3, 42e3, 47e3, 1e6]
rows = []
for v in U:
    y, A, pid, FL_ = PR.load(v)
    u, inv, r, Fu = RF.pixel_scores(y, A, pid, FL_, th)
    F, L = Fu
    frac = r*np.sqrt(np.maximum(F, 0)/JD.GAIN + 2*JD.RN**2)/np.maximum(F, 1)*100
    rows.append(np.column_stack([F, np.minimum(L, 50e3), frac, np.full(len(F), v.startswith('trappist1'))]))
D = np.concatenate(rows)
lines = [f'{len(U)} usual-position visits; median over pixels of the leftover RMS, % of the pixel light '
         f'(n pixels); rows: light per group; columns: level reached']
lines.append(f'{"light DN/group":16s}' + ''.join(f'{f"{LB[j]/1e3:.0f}-{min(LB[j+1], 5e4)/1e3:.0f}k":>16s}'
                                               for j in range(len(LB) - 1)))
for i in range(len(FB) - 1):
    cells = []
    for j in range(len(LB) - 1):
        m = (D[:, 0] >= FB[i]) & (D[:, 0] < FB[i + 1]) & (D[:, 1] >= LB[j]) & (D[:, 1] < LB[j + 1])
        cells.append(f'{np.median(D[m, 2]):7.3f} ({m.sum():5d})' if m.sum() >= 20 else ' '*16)
    lines.append(f'{f"{FB[i]:.0f}-{FB[i+1]:.0f}":16s}' + ''.join(f'{c:>16s}' for c in cells))
txt = '\n'.join(lines)
print(txt)
Path('runs/prism_multi/diff/leftover_vs_level.txt').write_text(txt + '\n')
