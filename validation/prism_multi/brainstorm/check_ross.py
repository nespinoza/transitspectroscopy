"""Ross 458C (300 groups, ~0.3 kDN per group at the peak): a hand-off resolved in time. Median ramps
of one segment, cropped around the spectral peak; linearised rate of each pixel against time."""

import os, sys, urllib.request, numpy as np, json
from astropy.io import fits

d, name, out = sys.argv[1:4]
p = f'{d}/{name}_uncal.fits'
if not os.path.exists(p):
    urllib.request.urlretrieve(
        f'https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/{name}_uncal.fits', p
    )
print('file GB', os.path.getsize(p) / 1e9, flush=True)
h = fits.open(p, memmap=True, do_not_scale_image_data=True)
sci = h['SCI'].data
bz = h['SCI'].header.get('BZERO', 0)
print(sci.shape, h[0].header.get('INTSTART'), h[0].header.get('INTEND'), flush=True)
r0, r1, c0, c1 = 6, 26, 96, 122
n = min(sci.shape[0], 40)
cube = np.array(sci[:n, :, r0:r1, c0:c1]).astype(np.float32) + bz
bgrows = (np.array(sci[:n, :, 28:32, c0:c1]).astype(np.float32) + bz).mean(axis=2, keepdims=True)
cube = cube - bgrows
m = np.median(cube, axis=0)
np.savez(out, m=m, r0=r0, c0=c0)
print('saved', out, m.shape, flush=True)
