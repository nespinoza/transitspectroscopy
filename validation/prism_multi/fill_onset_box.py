"""Does the remaining transit misfit at high fill live inside the column, or leave it?

Patch arrays from alam_residual_maps.py (model already matched to each visit's low-level depth). For each
group and column, the apparent depth (out - in)/out of a box summed over rows and columns, relative to the
groups whose brightest pixel is below 30 kDN, data minus model. Sharing between rows conserves the sum of the
column; charge moving sideways or past rows 11-19 does not. Boxes: rows 11-19 or 8-23, one column or the
column with its two neighbours (patch interior only).
  python prism_multi/fill_onset_box.py D1      (from validation/)
Output: runs/prism_multi/pixel/fill_onset_box_<tag>.txt
"""
import sys
from pathlib import Path
import numpy as np

TAG = sys.argv[1]
OUT = Path('runs/prism_multi/pixel')
z = np.load(OUT/f'alam_maps_{TAG}.npz')
rows = z['rows']
BOX = {'rows 11-19, 1 col': ((rows >= 11) & (rows <= 19), 0), 'rows 8-23, 1 col': (rows >= 0, 0),
       'rows 11-19, 3 cols': ((rows >= 11) & (rows <= 19), 1), 'rows 8-23, 3 cols': (rows >= 0, 1)}
BINS = ((30e3, 40e3), (40e3, 45e3), (45e3, 49e3), (49e3, 53e3), (53e3, 56e3), (56e3, 1e9))
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


for k in z['visits']:
    Xo, Xi, Mo, Mi, sX = (z[f'{k}_{q}'] for q in ('Xo', 'Xi', 'Mo', 'Mi', 'sigX'))
    pk = Xo.max(1)[:, 1:-1]                      # brightest pixel of the central column, interior columns
    log(f'\n{k} (depth {float(z[k + "_Dd"])*1e6:.0f} ppm): data - model of the apparent depth relative to groups '
        '< 30 kDN (ppm), by the brightest pixel at the end of the group')
    log('  ' + ' '*14 + ''.join(f'{lo/1e3:4.0f}-{min(hi, 99e3)/1e3:<4.0f}kDN     ' for lo, hi in BINS))
    for name, (rs, dc) in BOX.items():
        def box(A):
            S = A[:, rs].sum(1)
            return S[:, 1:-1] if dc == 0 else S[:, :-2] + S[:, 1:-1] + S[:, 2:]
        co, ci, mo, mi = box(Xo), box(Xi), box(Mo), box(Mi)
        se = np.sqrt(box(sX**2))
        dd, md, ed = (co - ci)/co, (mo - mi)/mo, se/co
        w = 1/ed**2
        ref = pk < 3e4
        r = np.sum((w*(dd - md))[ref])/w[ref].sum()
        out = []
        for lo, hi in BINS:
            s = (pk >= lo) & (pk < hi)
            if s.sum() < 2:
                out.append(' '*18)
                continue
            v = np.sum((w*(dd - md))[s])/w[s].sum() - r
            e = max(np.sqrt(1/w[s].sum() + 1/w[ref].sum()), np.std((dd - md)[s])/np.sqrt(s.sum()))
            out.append(f'{v*1e6:+5.0f} +-{e*1e6:3.0f} ({s.sum():2d})  ')
        log(f'  {name:18s}' + ''.join(out))
(OUT/f'fill_onset_box_{TAG}.txt').write_text('\n'.join(lines) + '\n')
