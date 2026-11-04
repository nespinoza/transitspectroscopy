"""Quick data-only checks on the compact ramps."""

import glob, json, numpy as np

RUN = 'runs/prism_multi'


def load(pattern, rng=None):
    rs, fi = [], []
    for f in sorted(glob.glob(f'{RUN}/ramps_{pattern}_*.npz')):
        if '.part' in f:
            continue
        a = np.load(f)
        rs.append(a['ramps'].astype(np.float32))
        fi.append(a['first_int'])
        rows, cols = a['rows'], a['cols']
        block = int(a['block'])
        mask = a['mask_dq']
    R, fi = np.concatenate(rs), np.concatenate(fi)
    if rng:
        m = np.any([(fi >= lo) & (fi + block <= hi) for lo, hi in rng], axis=0)
        R, fi = R[m], fi[m]
    return R, fi, block, rows, cols, mask


OOT = {
    'wasp39': ('wasp39_04101', [(1000, 8200), (15900, 21500)]),
    'trappist1a': ('trappist1_1331o001_04101', [(1000, 4700), (7500, 10497)]),
    'hats72': ('hats72_04101', [(1000, 7400), (19400, 23600)]),
    'wasp103': ('wasp103_04102', [(1000, 7500), (14800, 25791)]),
    'toi4010': ('toi4010_04102', [(1000, 4600), (9600, 11583)]),
    'teegarden': ('teegarden_04101', [(1000, 15000), (16800, 26365)]),
    'lp791': ('lp791_04101', [(1000, 4500), (7300, 8175)]),
    'ph2a': ('ph2_04101', [(1000, 13000)]),
    'toi3714': ('toi3714_04101', [(1000, 5500), (11000, 16700)]),
    'kepler51': ('kepler51_04101', [(1000, 4800), (10300, 10700)]),
    'wd0145': ('wd0145_03101', [(60, 467)]),
    'kepler167': ('kepler167_04101', [(1000, 22368)]),
}
out = {}
meds = {}
for t, (p, rng) in OOT.items():
    R, fi, block, rows, cols, mask = load(p, rng)
    meds[t] = np.median(R, axis=0)
    # 1. zero read: noise of the column-sum signal per block, absolute read vs difference
    if t in ('wasp39', 'trappist1a', 'kepler167', 'hats72'):
        r0, c = list(rows).index(10), [list(cols).index(j) for j in range(100, 113)]
        S = R[:, :, r0 : r0 + 11][:, :, :, c].sum(2)  # (blocks, reads, cols)
        pair = (S[1:] - S[:-1]) / np.sqrt(2)  # block-to-block noise (no trends)
        sd = 1.4826 * np.median(np.abs(pair - np.median(pair, 0)), 0)  # (reads, cols)
        m = np.median(S, 0)
        rows_txt = []
        for k in range(1, min(S.shape[1], 5)):
            rel_abs = np.median(sd[k] / m[k])  # X_k absolute (reset as zero point)
            diff = S[:, k] - S[:, 0]
            pd = (diff[1:] - diff[:-1]) / np.sqrt(2)
            sdd = 1.4826 * np.median(np.abs(pd - np.median(pd, 0)), 0)
            rel_diff = np.median(sdd / np.median(diff, 0))
            rows_txt.append(
                (k, float(rel_abs * 1e6), float(rel_diff * 1e6), float(rel_diff / rel_abs))
            )
        out[t] = rows_txt
        print(
            t,
            'column-sum per block noise: read k, ppm absolute X_k, ppm X_k - X_0, ratio',
            [tuple(round(x, 2) for x in r) for r in rows_txt],
            flush=True,
        )
# 2. plateau level vs rate, pixels that plateau in several visits
print('\nplateau (last read where last increment < 5% of first, X > 45k) vs per-visit rate')
names = [
    t
    for t in meds
    if meds[t].shape[0] >= 3 and t not in ('kepler51', 'wd0145', 'kepler167', 'toi3714')
]
pl = {}
rate = {}
for t in names:
    x = meds[t]
    inc = np.diff(x, axis=0)
    ok = (np.abs(inc[-1]) < 0.02 * x[0]) & (x[-1] > 45e3)
    pl[t] = np.where(ok, x[-1], np.nan)
    rate[t] = x[0]
ref = np.nanmedian(np.stack([pl[t] for t in names]), axis=0)
for t in names:
    dx = pl[t] - ref
    good = np.isfinite(dx)
    r = rate[t][good]
    print(
        f'{t:12s} n {good.sum():4d}: median plateau - all-visit median '
            f'{np.nanmedian(dx):7.1f} DN, sd '
                f'{1.4826 * np.nanmedian(np.abs(dx[good] - np.nanmedian(dx))):6.1f}; median '
                    f'rate {np.median(r):7.0f} DN/group'
    )
# 2b within a pixel, across visits: slope of plateau vs log(arriving rate)
X, Y = [], []
for t in names:
    good = np.isfinite(pl[t] - ref)
    X.append(np.log(rate[t][good]))
    Y.append((pl[t] - ref)[good])
X, Y = np.concatenate(X), np.concatenate(Y)
keep = np.abs(Y) < 500
p = np.polyfit(X[keep], Y[keep], 1)
print(
    f'plateau offset vs ln(first-read rate): slope {p[0]:.1f} DN per e-fold ({keep.sum()} '
        f'pixel-visits)'
)
# 3. hot pixels as charge sources: neighbours' excess relative to the next ring
print(
    '\nhot pixels: increment excess of neighbours / hot pixel increment (ppm of hot), visits '
        'with faint background there'
)
for hr, hc in ((9, 257), (21, 130)):
    for t in ('kepler51', 'wd0145', 'kepler167', 'trappist1a', 'wasp39'):
        x = meds[t]
        i, j = list(rows).index(hr), list(cols).index(hc)
        if not (2 <= i < x.shape[1] - 2):
            continue
        hot = x[-1, i, j] - x[0, i, j]
        vals = {}
        for name, offs, ring in (
            ('h', [(0, 1), (0, -1)], [(0, 2), (0, -2)]),
            ('v', [(1, 0), (-1, 0)], [(2, 0), (-2, 0)]),
            ('d', [(1, 1), (1, -1), (-1, 1), (-1, -1)], [(2, 2), (2, -2), (-2, 2), (-2, -2)]),
        ):
            a = np.mean([x[-1, i + dy, j + dx] - x[0, i + dy, j + dx] for dy, dx in offs])
            b = np.mean([x[-1, i + dy, j + dx] - x[0, i + dy, j + dx] for dy, dx in ring])
            vals[name] = (a - b) / hot
        print(
            f'  hot ({hr},{hc}) {t:11s} read 0 {x[0, i, j]:7.0f} last {x[-1, i, j]:7.0f}: h '
                f'{vals["h"] * 100:6.2f}% v {vals["v"] * 100:6.2f}% d {vals["d"] * 100:6.2f}% '
                    f'(per neighbour)'
        )
np.savez('runs/prism_multi/brainstorm/meds.npz', **{t: meds[t] for t in meds}, rows=rows, cols=cols)
