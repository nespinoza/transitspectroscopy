"""Is charge lost when pixels fill? Column sums in the linearised domain (lamp own curve), per read:
total linearised increment over the first-read rate, with and without the pixels that have stopped
collecting. Raw counts for comparison. The own curve is extrapolated beyond ~50 kDN."""

import glob, numpy as np

T = 'runs/prism_multi/brainstorm/'
SC = 6e4
e = np.load(T + 'lamp_own_curve.npy')
L = lambda x: (x / SC + sum(c * (x / SC) ** (n + 2) for n, c in enumerate(e))) * SC
m = np.load(T + 'meds.npz')
rows, cols = m['rows'], m['cols']
print(
    'columns: core row at last read full; sum over rows 8-23; per read: raw increment/first '
        'increment, linearised increment/first; plateau pixels contribute their small increments'
)
for t in (
    'wasp39',
    'hats72',
    'toi4010',
    'wasp103',
    'trappist1a',
    'teegarden',
    'lp791',
    'ph2a',
    'toi3714',
    'kepler167',
):
    x = m[t]
    K = x.shape[0]
    q = L(np.maximum(x, 0.0))
    inc = np.diff(np.r_[np.zeros((1,) + x.shape[1:]), x], axis=0)
    qinc = np.diff(np.r_[np.zeros((1,) + x.shape[1:]), q], axis=0)
    plate = (x > 52e3) & (x >= x[-1] - 1500.0)
    full_cols = plate[-1].sum(0) >= 1
    ok = np.isin(cols, np.arange(60, 175))
    for name, sel in (
        ('with a full pixel at the end', full_cols & ok),
        ('no full pixel, bright (>30 kDN)', ~full_cols & ok & (x[-1].max(0) > 3e4)),
    ):
        if sel.sum() < 2:
            continue
        s_raw = inc[:, :, sel].sum(1)
        s_q = qinc[:, :, sel].sum(1)  # (reads, columns)
        ref_r, ref_q = s_raw[0], s_q[0]
        print(
            f'{t:11s} {name:32s} n {sel.sum():3d} raw '
            + ' '.join(f'{np.median(s_raw[k] / ref_r):.3f}' for k in range(K))
            + '  | linearised '
            + ' '.join(f'{np.median(s_q[k] / ref_q):.3f}' for k in range(K))
        )
# the same on the lamp-independent reference: Ross 458C
for label in ('ross_a', 'ross_b'):
    d = np.load(T + label + '.npz')
    mm = d['m']
    r = (mm[20] - mm[0]) / 20
    X = mm - mm[0] + r
    q = L(np.maximum(X, 0.0))
    tb = [(10, 50), (50, 100), (100, 150), (150, 200), (200, 250), (250, 299)]
    tot_q = [(q[b] - q[a]).sum() / (b - a) for a, b in tb]
    tot_x = [(X[b] - X[a]).sum() / (b - a) for a, b in tb]
    print(
        label,
        'window total per time bin, raw ',
        ' '.join(f'{v / tot_x[0]:.3f}' for v in tot_x),
        '| linearised',
        ' '.join(f'{v / tot_q[0]:.3f}' for v in tot_q),
        '| top pixel counts end',
        f'{X[-1].max():.0f}',
    )
