"""Fetch NIRSpec SUB512 NRS1 darks (NRSRAPID) from MAST and keep every integration's first groups; raw file deleted.

Unlike dark_fetch_reduce.py (medians only), this keeps the integrations apart, so the group-1 level can be
followed in time: integration to integration within a dark, dark to dark within a day, and epoch to epoch.
Per dark:
- ``raw``  (nints, NKEEP, 32, 512) uint16, raw counts of groups 1..NKEEP (BZERO already applied by astropy);
- ``rowmed`` (nints, min(ng, 40), 32) float32, median over columns of each row, groups 1..40;
- ``int_start`` (nints,) MJD UTC of each integration start (INT_TIMES), ``tgroup``, ``date``, ``superbias``
  (the CRDS superbias the pipeline would pick for this dark), ``ngroups``.
  python prism_multi/dark_fetch_ints.py <file-set name> ...   (from validation/; e.g. jw01130029001_02101_00001)
Output: runs/prism_multi/darks/ints_<file-set name>.npz
"""

import os
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np
from astropy.io import fits

os.environ.setdefault('CRDS_PATH', str(Path.home()/'crds_cache'))
os.environ.setdefault('CRDS_SERVER_URL', 'https://jwst-crds.stsci.edu')
import crds                                                    # noqa: E402

OUT = Path('runs/prism_multi/darks')
RAW = OUT/'raw'                                   # downloads only; nothing is run from here
RAW.mkdir(parents=True, exist_ok=True)
NKEEP, NROW = 6, 40
MIN_FREE = 3e9

for fs in sys.argv[1:]:
    dst = OUT/f'ints_{fs}.npz'
    if dst.exists():
        print('have', dst, flush=True)
        continue
    if shutil.disk_usage('.').free < MIN_FREE:
        sys.exit(f'less than {MIN_FREE/1e9:.0f} GB free; stopping before {fs}')
    p = RAW/f'{fs}_nrs1_uncal.fits'
    urllib.request.urlretrieve('https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/'
                               f'{fs}_nrs1_uncal.fits', p)
    with fits.open(p, memmap=False) as h:
        hd = h[0].header
        assert hd['SUBARRAY'] == 'SUB512' and hd['DETECTOR'] == 'NRS1' and hd['READPATT'] == 'NRSRAPID', fs
        sci = h['SCI'].data                               # (nints, ngroups, 32, 512)
        nint, ng = sci.shape[:2]
        raw = np.stack([np.asarray(sci[i, :NKEEP]) for i in range(nint)]).astype(np.uint16)
        rowmed = np.stack([np.median(np.asarray(sci[i, :NROW], dtype=np.float32), axis=2)
                           for i in range(nint)])
        try:
            it = h['INT_TIMES'].data
            t0 = np.asarray(it['int_start_MJD_UTC'], float)
        except KeyError:
            t0 = np.full(nint, np.nan)
        hh = {k: v for k, v in dict(hd).items() if isinstance(v, (str, int, float))}
        try:
            sb = Path(crds.getreferences(hh, reftypes=['superbias'], observatory='jwst')['superbias']).name
        except Exception as e:                            # noqa: BLE001
            sb = f'none ({e.__class__.__name__})'
        np.savez(dst, raw=raw, rowmed=rowmed, int_start=t0, ngroups=ng, nints=nint, date=hd['DATE-OBS'],
                 time=hd.get('TIME-OBS', ''), program=hd['PROGRAM'], tgroup=hd.get('TGROUP', np.nan),
                 substrt=(hd['SUBSTRT1'], hd['SUBSTRT2']), superbias=sb, expstart=hd.get('EXPSTART', np.nan))
    os.remove(p)
    print('saved', dst, hd['DATE-OBS'], ng, nint, sb, flush=True)
