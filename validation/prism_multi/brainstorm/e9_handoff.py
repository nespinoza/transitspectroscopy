"""E9, part 3: the hand-off resolved in time. For every pixel that fills in the slow ramps (with no
4-neighbour full until well after it), linearised rates of it and of the pixels around it before and
after the fill: where its light goes, by direction and distance, and how much is lost; the refusal
curve against counts; the window total against time. Run from validation/.
"""

import glob, sys

import numpy as np

B = 'runs/prism_multi/brainstorm/'
SC = 6e4
e = np.load(B + 'lamp_own_curve.npy')
L = lambda x: (x / SC + sum(c * (x / SC) ** (n + 2) for n, c in enumerate(e))) * SC
TARGETS = ('pg1057', 'lawd87', 'snap2', 'gd153')
R = 5  # half-size of the map
store = {}
for tname in TARGETS:
    maps, curves, own = [], [], []
    for f in sorted(glob.glob(f'{B}slow/{tname}_*.npz')):
        d = np.load(f)
        m = d['m']
        K, nr, nc = m.shape
        rate0 = (m[4] - m[0]) / 4
        X = m - m[0] + rate0
        q = L(X)
        last = np.median(np.diff(m[-8:], axis=0), axis=0)
        lam0 = (q[15] - q[3]) / 12
        # a filled pixel: bright, with a nearly flat end of ramp
        plateau = (X[-1] > 50e3) & (last < 0.15 * lam0) & (lam0 > 50)
        full_level = np.where(plateau, X[-1], np.inf)
        k_f = np.where(plateau, np.argmax(X >= full_level[None] - 300.0, axis=0), K + 1)
        n_events = 0
        for i, j in np.argwhere(plateau):
            if not (R <= i < nr - R and R + 1 <= j < nc - R - 1):
                continue
            kf = k_f[i, j]
            if kf < 45 or kf > K - 30:
                continue
            nb4 = np.array([k_f[i - 1, j], k_f[i + 1, j], k_f[i, j - 1], k_f[i, j + 1]])
            if nb4.min() < kf + 25:
                continue
            # light of the pixel: early rate, and rates before/after per neighbour
            w0, w1 = max(kf - 45, 3), kf - 8
            w2, w3 = kf + 6, min(kf + 26, K - 1)
            t = np.arange(K)
            before = np.zeros((2 * R + 1, 2 * R + 3))
            after = np.zeros_like(before)
            for a, dy in enumerate(range(-R, R + 1)):
                for b, dx in enumerate(range(-R - 1, R + 2)):
                    y = q[w0:w1, i + dy, j + dx]
                    p = np.polyfit(t[w0:w1], y, 2)
                    tm = 0.5 * (w2 + w3)
                    before[a, b] = np.polyval(np.polyder(p), tm)  # extrapolated rate
                    after[a, b] = (q[w3, i + dy, j + dx] - q[w2, i + dy, j + dx]) / (w3 - w2)
            lam = np.polyval(np.polyder(np.polyfit(t[3:25], q[3:25, i, j], 2)), 3.0)
            maps.append((after - before) / lam)
            # refusal: rate against counts, for this pixel and its 4-neighbours
            c = []
            xb = np.arange(30e3, 56.5e3, 1e3)
            for lo in xb:
                k = np.nonzero((X[:, i, j] >= lo) & (X[:, i, j] < lo + 1e3))[0]
                if len(k) >= 2:
                    rt = (q[k[-1], i, j] - q[k[0], i, j]) / (k[-1] - k[0])
                    gain = sum(
                        (q[k[-1], i + a, j + b] - q[k[0], i + a, j + b]) / (k[-1] - k[0])
                        - (q[k0, i + a, j + b] - q[k0 - 15, i + a, j + b]) / 15.0
                        for (a, b), k0 in zip(((-1, 0), (1, 0), (0, -1), (0, 1)), [20] * 4)
                    )
                    c.append((rt / lam, gain / lam))
                else:
                    c.append((np.nan, np.nan))
            curves.append(c)
            n_events += 1
        win = np.abs(np.arange(nr)[:, None] - np.argmax(np.median(rate0[:, 60:200], axis=1))) <= 9
        total = [
            (q[b, win.ravel()] - q[a, win.ravel()]).sum() / (b - a)
            for a, b in zip(
                range(5, K - 10, max((K - 15) // 8, 1)),
                range(5 + max((K - 15) // 8, 1), K, max((K - 15) // 8, 1)),
            )
        ]
        print(
            f'{f[-12:]}: {K} reads, rate top {np.percentile(lam0, 99.95):.0f} DN/group, '
                f'filled {plateau.sum()}, '
            f'clean events {n_events}, peak last {np.percentile(X[-1], 99.9):.0f}; window total '
            f'rate rel. first bin: ' + ' '.join(f'{v / total[0]:.3f}' for v in total),
            flush=True,
        )
    if maps:
        maps = np.array(maps)
        med = np.median(maps, axis=0)
        print(
            f'== {tname}: {len(maps)} events. Gain of each pixel after the fill, % of the '
                f'filled pixel light'
        )
        print('      dx ' + ' '.join(f'{dx:6d}' for dx in range(-R - 1, R + 2)))
        for a, dy in enumerate(range(-R, R + 1)):
            print(f'  dy{dy:+3d} ' + ' '.join(f'{100 * v:6.2f}' for v in med[a]))
        cen = med[R, R + 1]
        o = med.copy()
        o[R, R + 1] = 0.0
        print(
            f'  own rate change {100 * cen:.1f}%; sum of the others {100 * o.sum():.1f}%; rows +-1 '
            f'{100 * (o[R - 1].sum() + o[R + 1].sum()):.1f}% ; same row {100 * o[R].sum():.1f}%; '
            f'rows +-2 {100 * (o[R - 2].sum() + o[R + 2].sum()):.1f}% ; beyond '
                f'{100 * (o[: R - 2].sum() + o[R + 3 :].sum()):.1f}%'
        )
        store[tname] = med
        cu = np.nanmedian(np.array(curves, float), axis=0)
        print('  counts (kDN): rate/light, sum of gain in the 4 neighbours / light')
        print(
            '   '
            + ' '.join(
                f'{(30 + i):3d}:{cu[i, 0]:.3f}/{cu[i, 1]:+.3f}' for i in range(0, cu.shape[0], 2)
            )
        )
np.savez(B + 'e9_maps.npz', **store)
