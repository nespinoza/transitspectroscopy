"""Do any public long SUB512 ramps resolve the hand-off in time? Peak rate per group x groups from
the pipeline rate files, in the trace rows."""

import os, sys, urllib.request, numpy as np
from astropy.io import fits

OUT = sys.argv[1]
TGROUP = 0.22616
for fs, label in (
    ('jw05226001001_03101_00001', 'Ross 458C (300 groups)'),
    ('jw05226002001_02101_00001', 'Ross 458C, second exposure'),
    ('jw09033003001_04101_00001', 'WD 1856+534 (105 groups)'),
    ('jw01647001001_03101_00001', 'WD 0145+234 (33 groups)'),
    ('jw02454001001_04101_00001', 'Kepler-51 (17 groups)'),
    ('jw01118001001_03101_00001', '2MASS J1743 (10 groups)'),
):
    p = f'{OUT}/{fs}_rate.fits'
    try:
        if not os.path.exists(p):
            urllib.request.urlretrieve(
                'https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/'
                f'{fs}-seg001_nrs1_rate.fits',
                p,
            )
        h = fits.open(p)
        hd = h[0].header
        r = h['SCI'].data
        dq = h['DQ'].data
        g = hd.get('NGROUPS')
        rg = np.nan_to_num(r) * TGROUP
        ok = (dq & 1) == 0
        prof = np.nanmedian(rg, axis=1)
        pk = int(np.argmax(prof))
        col = rg[pk]
        top = np.argsort(rg[ok])[-5:]
        vals = np.sort(rg[ok])[-8:]
        sat = (dq & 2) != 0
        print(
            f'{label:32s} {fs}: {g} groups, {hd.get("NINTS")} ints; {hd.get("TARGNAME")}; '
                f'peak row {pk}; top rates {np.round(vals).astype(int).tolist()} DN/group; '
                    f'linear charge at the end of the ramp (top) {vals[-1] * g / 1e3:.0f} '
                        f'kDN; columns above 55 kDN linear {(col * g > 55e3).sum()}; pixels '
                            f'flagged saturated in DQ {sat.sum()}'
        )
    except Exception as e:
        print(label, fs, 'failed:', e)
