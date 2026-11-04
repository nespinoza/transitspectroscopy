"""E7: is the linearised column sum immune to pointing jitter, before and after a fill? The
amplitude of jitter across the dispersion per block comes from the first read (rows above minus
below the core); each column-sum read is regressed on it. E12: far-field charge: linearised rate
of faint far pixels, early against late reads, in visits with and without full pixels. Run from
validation/.
"""

import sys

import numpy as np
from scipy.ndimage import median_filter

sys.path.insert(0, 'prism_multi')
import prism_colsum_lc as C

L = C.own_curve('lamp')
VISITS = ('wasp39', 'hats72', 'toi4010', 'wasp103', 'trappist1a', 'lp791', 'ph2a', 'toi3714')
EXTRA = {'kepler167': 'kepler167_04101', 'teegarden': 'teegarden_04101'}
C.VISITS.update(EXTRA)
print(
    'E7: column-sum and row responses to jitter, per read, as a fraction of each signal per 1 unit'
)
print('of jitter (the fractional change of row core-1 at read 0); columns with a pixel full by the')
print('last read, then columns where none fills.')
for t in VISITS + tuple(EXTRA):
    ramps, times, first, rows, cols, block = C.load_blocks(C.VISITS[t])
    good = first >= 1000
    ramps = ramps[good]
    med = np.median(ramps, axis=0)
    prof = np.median(med[0][:, (cols > 80) & (cols < 200)], axis=1)
    i0 = int(np.argmax(prof))
    K = med.shape[0]
    r_sel = np.abs(rows - rows[i0]) <= 5
    cs = np.nonzero((cols > 60) & (cols < 175))[0]
    # jitter amplitude: (row core-1 - row core+1) fractional change at read 0, slow trends removed
    up = ramps[:, 0, i0 - 1][:, cs].sum(1)
    dn = ramps[:, 0, i0 + 1][:, cs].sum(1)
    a = up / np.median(up) - dn / np.median(dn)
    a = a - median_filter(a, 41, mode='nearest')
    print(
        f'{t:11s} rms jitter amplitude {1e6 * a.std():6.0f} ppm per block; K {K}, core row '
            f'{rows[i0]}'
    )
    full = (med[-1, r_sel] > 52e3).any(0)
    for name, m in (
        ('filled', full[cs]),
        ('no fill', ~full[cs] & (med[-1, r_sel][:, cs].max(0) > 3e4)),
    ):
        if m.sum() < 4:
            continue
        cc = cs[m]
        row_resp, col_resp = [], []
        for k in range(K):
            q = L(ramps[:, k, r_sel][:, :, cc])
            s = q.sum(1).sum(1)
            s = s / np.median(s) - 1
            s = s - median_filter(s, 41, mode='nearest')
            col_resp.append(np.polyfit(a, s, 1)[0])
            r = q[:, list(np.nonzero(r_sel)[0]).index(i0 - 1)].sum(1)
            r = r / np.median(r) - 1
            r = r - median_filter(r, 41, mode='nearest')
            row_resp.append(np.polyfit(a, r, 1)[0])
        print(
            f'   {name:8s} n {m.sum():3d}: column sum '
            + ' '.join(f'{v:+.4f}' for v in col_resp)
            + '  | row core-1 '
            + ' '.join(f'{v:+.3f}' for v in row_resp)
        )
    # E12: far pixels. Rate through the lamp curve in each interval, relative to interval 1
    x = L(med)
    inc = np.diff(x, axis=0)
    far = np.abs(rows - rows[i0]) >= 5
    filled_cols = (med[-1, r_sel] > 52e3).any(0)
    dist = np.array([np.min(np.abs(cols - c)) if False else 0 for c in cols])
    fc = cols[filled_cols]
    if len(fc):
        dist = np.min(np.abs(cols[:, None] - fc[None]), axis=1)
    else:
        dist = np.full(len(cols), 999)
    for nm, sel in (
        ('same cols, 5+ rows off', filled_cols),
        ('10-30 cols away', (dist >= 10) & (dist <= 30)),
        ('60+ cols away', (dist >= 60) & (cols < 330)),
    ):
        if sel.sum() < 4:
            continue
        s = inc[:, far][:, :, sel].sum((1, 2))
        print(
            f'   far rows, {nm:24s} n {sel.sum():3d}: rate per interval rel. to first '
            + ' '.join(f'{v / s[0]:.4f}' for v in s)
            + f'; rate {s[0] / far.sum() / sel.sum():.0f} DN/group/pix'
        )
