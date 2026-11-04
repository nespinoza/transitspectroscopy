"""Slit-edge sharing from the lamp: charge gained or lost per row against the own curve alone, then
a simple law. Reports the residual per row to see whether the law describes the edge at all."""

import numpy as np

T = 'runs/prism_multi/brainstorm/'
d = np.load(T + 'lamp_meds.npz')
e = np.load(T + 'lamp_own_curve.npy')
SC = 6e4
gx = np.linspace(0, 1.05, 2201)
lx = gx + sum(c * gx ** (n + 2) for n, c in enumerate(e))
g = lambda s: np.interp(s / SC, lx, gx) * SC
L = lambda x: (x / SC + sum(c * (x / SC) ** (n + 2) for n, c in enumerate(e))) * SC
m = np.mean([d[k] for k in ('2024', '2025', '2026')], axis=0)  # three epochs
K = m.shape[0]
t = np.arange(K) + 1.0
rate0 = (m[10] - m[0]) / 10
good = np.nonzero(np.median(rate0[9:21], axis=0) > 300)[0]
# linearised counts per row, column median after normalising by the column's interior rate
X = m - m[0] + rate0
q = L(np.maximum(X, 0.0))
rows = np.arange(4, 26)
intr = np.median(rate0[9:21][:, good], axis=0)
print(
    'row: linearised rate (DN/group, per unit interior 430) early (groups 5-25), late (last '
        '20), late-early, as fraction of the interior rate'
)
prof = {}
for i in rows:
    qi = q[:, i, good]
    early = np.median((qi[25] - qi[5]) / 20 / intr)
    late = np.median((qi[-1] - qi[-21]) / 20 / intr)
    prof[i] = (early, late)
    print(
        f'  {i:2d}: {early * 430:8.2f} {late * 430:8.2f} {(late - early) * 430:8.2f}   '
            f'{late - early:+.4f}   counts end {np.median(X[-1, i, good]):7.0f}'
    )
tot = sum(prof[i][1] - prof[i][0] for i in rows)
print('sum over rows of the change', round(tot, 4), 'of one interior pixel')
for name, rr in (('low edge (rows 4-13)', range(4, 14)), ('high edge (rows 16-25)', range(16, 26))):
    print(name, ' '.join(f'{i}:{prof[i][1] - prof[i][0]:+.4f}' for i in rr))
# time course of the gain in the edge rows: linearised increment per group against the counts
# of row 8 / 21
print(
    'time course: linearised increment in rows 6, 7, 8, 22, 23 relative to the interior (per '
        'unit of interior rate), in 5 time bins'
)
tb = [(5, 25), (25, 45), (45, 65), (65, 85), (85, 109)]
for i in (5, 6, 7, 8, 21, 22, 23, 24):
    print(
        f'  {i:2d}: '
        + ' '.join(
            f'{np.median((q[b, i, good] - q[a, i, good]) / (b - a) / intr):8.4f}' for a, b in tb
        )
    )
np.savez(
    T + 'lamp_edge_profile.npz',
    rows=rows,
    early=np.array([prof[i][0] for i in rows]),
    late=np.array([prof[i][1] for i in rows]),
)
