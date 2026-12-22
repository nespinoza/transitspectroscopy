"""Detector row 14, column 125 (window coordinates) in TRAPPIST-1 obs 53: raw ramps through the visit, next to its neighbours,
and the excess over the neighbours' mean. Reads the uncal files; one pixel row only."""
import glob
import os

import numpy as np
from astropy.io import fits

P0 = 'data/trappist1_01981o053/jw01981053001_04101_00001-seg00%d_nrs1_uncal.fits'
f = sorted(glob.glob(os.path.expanduser('~/crds_cache/references/jwst/nirspec/jwst_nirspec_mask_*.fits')))[-1]
with fits.open(f) as h:
    v = int(h['DQ'].data[958 + 14, 1024 + 125])
    print(os.path.basename(f), 'flags', v, [str(r['NAME']) for r in h['DQ_DEF'].data if v & int(r['VALUE'])])
R, Z = [], []
for s in (1, 2):
    with fits.open(P0 % s, memmap=True, do_not_scale_image_data=True) as h:
        n = h['SCI'].shape[0]
        for a in range(0, n, 250):
            R.append(np.median(np.asarray(h['SCI'].section[a:a + 250, :, 12:17, 122:129], float), 0) + 32768)
R = np.array(R)
print('window rows 12-16, columns 122-128, first read (raw DN), start of the visit:')
print(R[0, 0].astype(int))
ex = R[:, :, 2, 3] - .5*(R[:, :, 2, 2] + R[:, :, 2, 4])
print('excess over the mean of columns 124 and 126, per read (DN); one line per 1000 integrations')
for i in range(0, len(R), 4):
    print(f'{250*i:6d}', ex[i].astype(int), ' differences', np.diff(ex[i]).astype(int))
dx, nb = np.diff(R[:, :, 2, 3], axis=1), np.diff(.5*(R[:, :, 2, 2] + R[:, :, 2, 4]), axis=1)
print('last group difference against the neighbours', np.round(dx[::4, -1]/nb[::4, -1], 3))
