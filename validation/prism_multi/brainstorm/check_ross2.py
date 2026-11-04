"""Ross 458C: what happens around the pixels that fill, in time. Linearised (lamp own curve) rate
per pixel, per time bin; where the charge goes when the top pixels stop collecting."""

import sys, numpy as np

T = 'runs/prism_multi/brainstorm/'
SC = 6e4
e = np.load(T + 'lamp_own_curve.npy')
L = lambda x: (x / SC + sum(c * (x / SC) ** (n + 2) for n, c in enumerate(e))) * SC
for label, peak_row in (('ross_a', 15), ('ross_b', 19)):
    d = np.load(T + label + '.npz')
    m, r0, c0 = d['m'], int(d['r0']), int(d['c0'])
    K, nr, nc = m.shape
    rate0 = (m[20] - m[0]) / 20
    X = m - m[0] + rate0
    print(
        f'=== {label}: peak row {peak_row}; counts above the reset at the last read (rows x '
            f'columns)'
    )
    cols = list(range(101, 115))
    print('      ' + ' '.join(f'{c:6d}' for c in cols))
    for r in range(peak_row - 4, peak_row + 5):
        print(f'  {r:3d} ' + ' '.join(f'{X[-1, r - r0, c - c0]:6.0f}' for c in cols))
    print('  early rate (DN/group)')
    for r in range(peak_row - 4, peak_row + 5):
        print(f'  {r:3d} ' + ' '.join(f'{rate0[r - r0, c - c0]:6.1f}' for c in cols))
    q = L(np.maximum(X, 0.0))
    tb = [
        (10, 50),
        (50, 100),
        (100, 140),
        (140, 170),
        (170, 190),
        (190, 210),
        (210, 230),
        (230, 250),
        (250, 275),
        (275, 299),
    ]
    print('  time bins (groups):', tb)
    print(
        '  counts of the top pixels at the end of each bin; then linearised rate of pixels '
            'around them'
    )
    tops = [(peak_row, c) for c in range(105, 112)]
    for r, c in tops:
        print(f'   X ({r},{c}): ' + ' '.join(f'{X[b, r - r0, c - c0] / 1e3:6.1f}' for a, b in tb))
    print('  linearised rate per time bin (DN/group):')
    show = [
        (peak_row + dy, c)
        for dy in (-3, -2, -1, 0, 1, 2, 3)
        for c in (104, 105, 106, 107, 108, 109, 110, 111, 112)
    ]
    for r, c in show:
        print(
            f'   ({r},{c}): '
            + ' '.join(
                f'{(q[b, r - r0, c - c0] - q[a, r - r0, c - c0]) / (b - a):7.1f}' for a, b in tb
            )
        )
    # budget: sum over the window of the linearised rate per time bin, against the early rate
    rows = [i for i in range(nr) if abs(i + r0 - peak_row) <= 6]
    colsel = [j for j in range(nc)]
    tot = [(q[b][rows][:, colsel] - q[a][rows][:, colsel]).sum() / (b - a) for a, b in tb]
    print('  window total linearised rate:', ' '.join(f'{x:8.0f}' for x in tot))
    print('  per row total:')
    for i in rows:
        print(
            f'   row {i + r0}: '
            + ' '.join(f'{(q[b, i, 4:22] - q[a, i, 4:22]).sum() / (b - a):8.1f}' for a, b in tb)
        )
