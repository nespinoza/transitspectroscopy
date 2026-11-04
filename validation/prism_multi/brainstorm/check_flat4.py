"""FLAT4 two-group lamp exposures (500 integrations): how bright, and what do the second read over
the first and the neighbour covariances say about the response in uniform light at a high rate?"""

import os, sys, urllib.request, numpy as np
from astropy.io import fits

LAMP = 'runs/prism_multi/brainstorm/lamp'
fs = 'jw09275001001_01203_00001'
p = f'{LAMP}/{fs}.fits'
if not os.path.exists(p):
    urllib.request.urlretrieve(
        'https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/'
            f'{fs}_nrs1_uncal.fits',
        p,
    )
c = fits.getdata(p, 'SCI').astype(np.float32)
print(c.shape, 'raw max', c.max())
m = np.median(c, axis=0)
d = m[1] - m[0]
print('increment per row at some columns')
for j in (106, 130, 150, 170, 200, 260, 320):
    print(f' col {j}: ' + ' '.join(f'{d[i, j]:7.0f}' for i in range(5, 26)))
print('along row 15 every 20 columns: ' + ' '.join(f'{d[15, j]:6.0f}' for j in range(0, 512, 20)))
print('max increment', d.max(), np.unravel_index(np.argmax(d), d.shape))
# photon transfer and neighbour correlation against the level, in the interior of the slit image
D = c[:, 1] - c[:, 0]
pair = (D[1:] - D[:-1]) / np.sqrt(2)
rows = np.arange(10, 20)
lev = d[rows]
edges = [100, 500, 1000, 2000, 4000, 6000, 8000, 12000, 16000, 24000, 32000, 48000]
var = np.var(pair[:, rows], axis=0)
cov_v = np.mean(pair[:, rows] * pair[:, rows + 1], axis=0)
cov_h = np.mean(pair[:, rows][:, :, 1:] * pair[:, rows][:, :, :-1], axis=0)
print('level bin, n, var/mean, r_vertical, r_horizontal')
for lo, hi in zip(edges[:-1], edges[1:]):
    k = (lev >= lo) & (lev < hi)
    if k.sum() < 10:
        continue
    kh = (lev[:, 1:] >= lo) & (lev[:, 1:] < hi)
    v = np.median((var[k] - 2 * 7.1**2) / lev[k])
    print(
        f'  {lo:6d}-{hi:6d}: {k.sum():5d} var/mean {v:.3f}  r_v '
            f'{np.median(cov_v[k] / var[k]):+.4f}  r_h {np.median(cov_h[kh] / var[:, 1:][kh]):+.4f}'
    )
