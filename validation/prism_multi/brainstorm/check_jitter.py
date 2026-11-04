"""Do block-to-block variations (pointing jitter) in the compact ramps probe the response next to
full pixels? SVD of the pre-transit blocks in columns 100-112, rows 10-20, all reads."""

import glob, numpy as np

RUN = 'runs/prism_multi'
rs, fi = [], []
for f in sorted(glob.glob(f'{RUN}/ramps_wasp39_04101_*.npz'))[:2]:
    a = np.load(f)
    rs.append(a['ramps'].astype(np.float32))
    fi.append(a['first_int'])
    rows, cols, block = a['rows'], a['cols'], int(a['block'])
R, fi = np.concatenate(rs), np.concatenate(fi)
m = (fi >= 1000) & (fi + block <= 8200)
R = R[m]
fi = fi[m]
rsel = np.nonzero((rows >= 10) & (rows <= 20))[0]
csel = np.nonzero((cols >= 100) & (cols <= 112))[0]
S = R[:, :, rsel][:, :, :, csel]
nb, K, nr, nc = S.shape
D = np.diff(np.concatenate([np.zeros((nb, 1, nr, nc), np.float32), S], 1), axis=1)
# remove slow trend per element: subtract a running median of 21 blocks
from scipy.ndimage import median_filter

T = median_filter(D, size=(21, 1, 1, 1), mode='nearest')
Z = D - T
sd = 1.4826 * np.median(np.abs(Z), axis=0)
sd = np.where(sd > 0.5, sd, 1e9)
Zw = np.clip(Z / sd, -6, 6).reshape(nb, -1)
u, s, vt = np.linalg.svd(Zw, full_matrices=False)
print(
    'blocks',
    nb,
    'singular values',
    np.round(s[:8], 1),
    ' noise-only expectation ~',
    round(np.sqrt(nb) + np.sqrt(Zw.shape[1]), 1),
)
frac = s[:6] ** 2 / np.sum(s**2)
print('variance fractions', np.round(frac, 4))
for mode in range(3):
    amp = (u[:, mode] * s[mode]).std()
    pat = vt[mode].reshape(K, nr, nc) * sd  # DN per unit of amplitude
    fr = pat * amp / np.median(D, axis=0)
    j = list(cols[csel]).index(106)
    print(
        f'mode {mode}: rms fractional change of the increment, column 106, ppm (rows 12-18 x reads)'
    )
    for i, r in enumerate(rows[rsel]):
        if 12 <= r <= 18:
            print(f'   {r}: ' + ' '.join(f'{1e6 * fr[k, i, j]:8.0f}' for k in range(K)))
# the white flux variation in the same blocks
wh = D[:, 0].sum((1, 2))
print(
    'rms white first-read block variation, ppm', 1e6 * np.std((wh - np.median(wh)) / np.median(wh))
)
