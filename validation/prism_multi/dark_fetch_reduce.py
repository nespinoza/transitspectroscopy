"""Fetch NIRSpec SUB512 NRS1 darks (NRSRAPID) from MAST and keep their median ramp; the raw file is deleted.

Per dark: median over integrations 2.. (the first integration has no reset history) of the raw counts,
groups 1-20 kept as they are and the mean of the later groups, plus the date. Reduced files are small
and are the input of pixel_offset_dark.py.
  python prism_multi/dark_fetch_reduce.py <file-set name> ...   (from validation/; e.g. jw01130029001_02101_00001)
Output: runs/prism_multi/darks/dark_<file-set name>.npz
"""

import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
from astropy.io import fits

OUT = Path('runs/prism_multi/darks')
OUT.mkdir(parents=True, exist_ok=True)
RAW = OUT/'raw'                                   # downloads only; nothing is run from here
RAW.mkdir(exist_ok=True)
KEEP = 20

for fs in sys.argv[1:]:
    dst = OUT/f'dark_{fs}.npz'
    if dst.exists():
        print('have', dst, flush=True)
        continue
    p = RAW/f'{fs}_nrs1_uncal.fits'
    urllib.request.urlretrieve('https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/'
                               f'{fs}_nrs1_uncal.fits', p)
    with fits.open(p, memmap=False) as h:
        hd = h[0].header
        assert hd['SUBARRAY'] == 'SUB512' and hd['DETECTOR'] == 'NRS1' and hd['READPATT'] == 'NRSRAPID', fs
        sci = h['SCI'].data                               # (nints, ngroups, 32, 512) uint16
        nint, ng = sci.shape[:2]
        ints = range(1, nint) if nint > 1 else range(nint)
        early = np.median(np.stack([sci[i, :KEEP].astype(np.float32) for i in ints]), axis=0)
        late = np.median(np.stack([sci[i, KEEP:].astype(np.float32).mean(0) for i in ints]), axis=0)
        np.savez(dst, early=early, late=late, ngroups=ng, nints=nint, date=hd['DATE-OBS'],
                 time=hd.get('TIME-OBS', ''), program=hd['PROGRAM'], tgroup=hd.get('TGROUP', np.nan))
    os.remove(p)
    print('saved', dst, hd['DATE-OBS'], ng, nint, flush=True)
