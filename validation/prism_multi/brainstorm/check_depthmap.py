"""Recorded fractional depth per (row, group) in WASP-39, no model: 1 - D_in/D_base, with D the
group increment, baseline linear through the pre and post medians. Shows how a real 2% dimming
propagates through each charge state."""

import glob, numpy as np

RUN = 'runs/prism_multi'


def load(pattern):
    rs, fi = [], []
    for f in sorted(glob.glob(f'{RUN}/ramps_{pattern}_*.npz')):
        if '.part' in f:
            continue
        a = np.load(f)
        rs.append(a['ramps'].astype(np.float32))
        fi.append(a['first_int'])
        rows, cols = a['rows'], a['cols']
        block = int(a['block'])
    return np.concatenate(rs), np.concatenate(fi), block, rows, cols


R, fi, block, rows, cols = load('wasp39_04101')
D = np.diff(np.concatenate([np.zeros((len(R), 1) + R.shape[2:], np.float32), R], 1), axis=1)
win = dict(pre=(1000, 8200), post=(15900, 21500), inn=(11240, 14240))
med, tc = {}, {}
for k, (a, b) in win.items():
    m = (fi >= a) & (fi + block <= b)
    med[k] = np.median(D[m], axis=0)
    tc[k] = np.mean(fi[m] + block / 2)
f = (tc['inn'] - tc['pre']) / (tc['post'] - tc['pre'])
base = med['pre'] * (1 - f) + med['post'] * f
dep = 1 - med['inn'] / base
np.savez(
    'runs/prism_multi/brainstorm/wasp39_depmap.npz',
    dep=dep,
    base=base,
    inn=med['inn'],
    rows=rows,
    cols=cols,
)
ng = D.shape[1]
print('group increments (DN) and recorded depth (ppm) per row; flat-bottom truth ~ 22.5-23k ppm')
for c in (106, 112, 90, 75, 66, 140):
    j = list(cols).index(c)
    print(f'--- column {c}')
    print('row  ' + ''.join(f'  D{k}(kDN) dep(ppm)  ' for k in range(ng)))
    for r in range(11, 20):
        i = list(rows).index(r)
        print(
            f'{r:3d}  '
            + ''.join(
                f'{base[k, i, j] / 1e3:8.2f} {1e6 * dep[k, i, j]:8.0f}    ' for k in range(ng)
            )
        )
