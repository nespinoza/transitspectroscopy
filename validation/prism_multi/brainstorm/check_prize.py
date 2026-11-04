"""What the reads after saturation can gain, per visit, in photon-count terms (info ~ Sum_rows X):
 A: differences only, reads before any pixel within +-2 rows, +-1 column is full (cut, ramp slope)
 B: same reads, with the reset as zero point
 C: all reads (ideal model; plateau pixels count up to where they fill)
Noise ratios per wavelength range."""

import numpy as np

T = 'runs/prism_multi/brainstorm/'
RUNS = 'runs/wasp39'
m = np.load(T + 'meds.npz')
rows, cols = m['rows'], m['cols']
spec = np.load(RUNS + '/prism/spec_trunccrds_seg001.npz')
wl = np.full(cols.shape, np.nan)
for a, c in enumerate(cols):
    i = np.nonzero(spec['x'] == c)[0]
    if len(i):
        wl[a] = spec['wavelengths'][i[0]]
sel = (rows >= 10) & (rows <= 20)
ranges = ((0.6, 0.8), (0.8, 1.0), (1.0, 1.3), (1.3, 1.6), (1.6, 1.85), (1.85, 2.06))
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
    inc = np.diff(np.r_[np.zeros((1,) + x.shape[1:]), x], axis=0)
    # at plateau: within 1500 DN of the pixel's own maximum, above 50 kDN, nearly flat afterwards
    pl = (x > 52e3) & (x >= x[-1] - 1500.0)
    near = np.zeros_like(pl)
    for dy in range(-2, 3):
        for dx in (-1, 0, 1):
            near |= np.roll(np.roll(pl, dy, 1), dx, 2)
    # reads kept: no pixel within reach at plateau at this read
    kept = ~near
    nk = kept.sum(0)  # reads kept per pixel
    lastk = np.where(nk > 0, nk - 1, 0)
    Xk = np.take_along_axis(x, lastk[None], 0)[0] * (nk > 0)
    Xfirst = x[0] * (nk > 1)
    Xall = np.where(
        pl.any(0), np.where(pl, 0, x).max(0), x[-1]
    )  # up to the last read not at plateau
    print(
        f'--- {t} ({K} reads): peak first read {np.percentile(x[0][sel], 99.9):.0f}, columns '
        f'with a full pixel: {pl[:, sel].any((0, 1)).sum()}'
    )
    print(
        '   range     cols  first-full-read  reads-kept(core)  noise A/B (zero point)  B/C '
        '(later reads)  A/C'
    )
    for lo, hi in ranges:
        c = (wl >= lo) & (wl < hi)
        if not c.any():
            continue
        s = sel[:, None] & c[None]
        A = np.maximum((Xk - Xfirst)[s].sum(), 1.0)
        B = np.maximum(Xk[s].sum(), 1.0)
        C = np.maximum(Xall[s].sum(), 1.0)
        core = np.argmax(x[-1][sel][:, c], axis=0)
        first_full = []
        for jj, j in enumerate(np.nonzero(c)[0]):
            pr = pl[:, sel, j].any(1)
            first_full.append(np.argmax(pr) if pr.any() else 99)
        rk = np.median(nk[sel][:, c].min(0))
        print(
            f'   {lo:.2f}-{hi:.2f} {c.sum():5d} {np.median(first_full):10.0f} {rk:14.0f} '
            f'{np.sqrt(B / A):18.2f} {np.sqrt(C / B):18.2f} {np.sqrt(C / A):12.2f}'
        )

# column rule: reads before any pixel of the column or its two neighbours is above XMAX (what the
# linearised column sum can use), against all reads, in photon-count terms
XMAX = 53e3
print('\ncolumn rule: reads before a pixel of the column (+-1) is above 53 kDN')
print('visit, range: reads usable (median), noise slopes only/zero point, zero point/all reads')
for t in ('wasp39', 'hats72', 'toi4010', 'wasp103', 'trappist1a', 'teegarden', 'lp791', 'ph2a'):
    x = m[t]
    K = x.shape[0]
    peak = x[:, sel].max(1)
    peak = np.maximum(np.maximum(peak, np.roll(peak, 1, 1)), np.roll(peak, -1, 1))
    usable = (peak < XMAX).sum(0)  # reads per column
    pl = (x > 52e3) & (x >= x[-1] - 1500.0)
    Xall = np.where(pl.any(0), np.where(pl, 0, x).max(0), x[-1])
    for lo, hi in ((0.8, 1.0), (1.0, 1.3), (1.3, 1.6), (1.6, 1.85)):
        c = np.nonzero((wl >= lo) & (wl < hi))[0]
        if not len(c):
            continue
        B = sum(x[max(usable[j] - 1, 0), sel, j].sum() for j in c)
        A = sum(max(x[max(usable[j] - 1, 0), sel, j].sum() - x[0, sel, j].sum(), 1.0) for j in c)
        C = Xall[sel][:, c].sum()
        print(
            f'{t:11s} {lo:.2f}-{hi:.2f}: reads {np.median(usable[c]):.0f}/{K}, '
            f'{np.sqrt(B / A):.2f}, {np.sqrt(C / B):.2f}'
        )
