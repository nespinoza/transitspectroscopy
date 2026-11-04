"""E9, part 4: the hand-off resolved in time in PG 1057+719 (250 groups, about 0.5 kDN per group,
five trace positions). Per column whose core fills: linearised rate of every row before and
after, against time since the fill, as a fraction of the core's light; refusal curve; horizontal
spill from the ends of the filled stretch. Plain measurement. Run from validation/.
"""

import glob

import numpy as np

B = 'runs/prism_multi/brainstorm/'
SC = 6e4
e = np.load(B + 'lamp_own_curve.npy')
L = lambda x: (x / SC + sum(c * (x / SC) ** (n + 2) for n, c in enumerate(e))) * SC
R = 6
BINS = ((6, 20), (20, 40), (40, 70))
gains = {b: [] for b in BINS}
ref_curve, horiz, totals = [], [], []
xb = np.arange(36e3, 56.6e3, 1e3)
for f in sorted(glob.glob(f'{B}slow/pg1057_*.npz')):
    m = np.load(f)['m']
    K, nr, nc = m.shape
    rate0 = (m[6] - m[0]) / 6
    X = m - m[0] + rate0
    q = L(X)
    t = np.arange(K)
    last = np.median(np.diff(m[-8:], axis=0), axis=0)
    lam0 = (q[20] - q[3]) / 17
    filled = (X[-1] > 50e3) & (last < 0.15 * lam0) & (lam0 > 50)
    k_f = np.where(filled, np.argmax(X >= X[-1][None] - 300.0, axis=0), K + 99)
    filled[:, 110 - 16 + 0 : 0] = filled[:, 110 - 16 + 0 : 0]
    hot = (14, 125 - 16)
    filled[hot] = False
    k_f[hot] = K + 99
    n_ev = 0
    for i, j in np.argwhere(filled):
        if not (R + 1 <= i < nr - R - 1):
            continue
        kf = k_f[i, j]
        if kf < 50 or kf > K - 30:
            continue
        if min(k_f[i - 1, j], k_f[i + 1, j]) < K:  # only the core of this column fills
            continue
        lam = (q[20, i, j] - q[3, i, j]) / 17.0
        for b in BINS:
            w2, w3 = kf + b[0], min(kf + b[1], K - 1)
            if w3 - w2 < 5:
                continue
            g = np.zeros(2 * R + 1)
            for a, dy in enumerate(range(-R, R + 1)):
                y = q[max(kf - 60, 3) : kf - 8, i + dy, j]
                tt = t[max(kf - 60, 3) : kf - 8]
                p = np.polyfit(tt, y, 1)  # rate before (with a slow rise)
                g[a] = ((q[w3, i + dy, j] - q[w2, i + dy, j]) / (w3 - w2) - p[0]) / lam
            gains[b].append(g)
        c = []
        for lo in xb:
            k = np.nonzero((X[:, i, j] >= lo) & (X[:, i, j] < lo + 1e3))[0]
            if len(k) < 2:
                c.append((np.nan, np.nan))
                continue
            rate = (q[k[-1], i, j] - q[k[0], i, j]) / (k[-1] - k[0]) / lam
            nb = (
                sum(
                    (q[k[-1], i + d, j] - q[k[0], i + d, j]) / (k[-1] - k[0])
                    - (q[20, i + d, j] - q[3, i + d, j]) / 17.0
                    for d in (-1, 1)
                )
                / lam
            )
            c.append((rate, nb))
        ref_curve.append(c)
        n_ev += 1
        # end of a filled stretch: horizontal neighbour that never fills
        for dx in (-1, 1):
            if k_f[i, j + dx] > K and lam0[i, j + dx] > 50:
                w2, w3 = kf + 6, min(kf + 40, K - 1)
                y = q[max(kf - 60, 3) : kf - 8, i, j + dx]
                p = np.polyfit(t[max(kf - 60, 3) : kf - 8], y, 1)
                gh = ((q[w3, i, j + dx] - q[w2, i, j + dx]) / (w3 - w2) - p[0]) / lam
                yv = [
                    np.polyfit(
                        t[max(kf - 60, 3) : kf - 8], q[max(kf - 60, 3) : kf - 8, i + d, j], 1
                    )[0]
                    for d in (-1, 1)
                ]
                gv = [
                    ((q[w3, i + d, j] - q[w2, i + d, j]) / (w3 - w2) - p_) / lam
                    for d, p_ in zip((-1, 1), yv)
                ]
                horiz.append((gh, gv[0], gv[1], lam0[i, j + dx] / lam))
    print(f'{f[-12:]}: filled {filled.sum()}, column events {n_ev}', flush=True)
print('Gain per row offset, percent of the core light (median over columns), after the fill')
print('          ' + ' '.join(f'{dy:+6d}' for dy in range(-R, R + 1)) + '   sum without own   own')
for b in BINS:
    g = np.array(gains[b])
    med = np.median(g, axis=0)
    o = med.copy()
    o[R] = 0
    print(
        f'  +{b[0]:2d}-{b[1]:2d} n{len(g):3d} '
        + ' '.join(f'{100 * v:6.1f}' for v in o)
        + f'    {100 * o.sum():6.1f}   {100 * med[R]:6.1f}'
    )
c = np.nanmedian(np.array(ref_curve, float), axis=0)
print('counts (kDN): own rate/light, gain in rows +-1/light, sum (1 means conserved)')
for x_, v in zip(xb, c):
    print(f'   {x_ / 1e3:4.0f}: {v[0]:.3f} {v[1]:+.3f} {v[0] + v[1]:.3f}')
h = np.array(horiz)
if len(h):
    print(
        f'ends of filled stretches, n {len(h)}: gain horizontal neighbour '
            f'{100 * np.median(h[:, 0]):.1f}% ; rows -1, +1 of the filled pixel '
        f'{100 * np.median(h[:, 1]):.1f}%, {100 * np.median(h[:, 2]):.1f}%; neighbour/filled '
            f'light ratio {np.median(h[:, 3]):.2f}'
    )
np.savez(
    B + 'e9_column.npz', **{f'g{b[0]}': np.array(gains[b]) for b in BINS}, curve=c, xb=xb, horiz=h
)
