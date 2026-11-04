"""E9, part 2: fetch the fixed-slit SUB512 PRISM ramps that pass full well slowly, and keep the
median ramp of each exposure: raw minus superbias minus the outer rows, columns 16-335, all 32 rows.
Run from validation/ with -I.
"""

import os, sys, json, urllib.request
from pathlib import Path

import numpy as np
from astropy.io import fits

OUT = Path('runs/prism_multi/brainstorm/slow')
TMP = Path('data/prism_multi_tmp2')
CR = os.path.expanduser('~/crds_cache/references/jwst/nirspec')
EXPOSURES = {
    'pg1057': [f'jw04497009001_05101_0000{i}' for i in range(1, 6)],
    'lawd87': [f'jw04497008001_05101_0000{i}' for i in range(1, 6)],
    'snap2': [f'jw04498020001_03102_0000{i}' for i in range(1, 6)],
    'gd153': [f'jw01537010001_05101_0000{i}' for i in range(1, 6)],
    'tyc4433': [f'jw01487012001_04101_0000{i}' for i in range(1, 10)],
    'c26202': [f'jw04498121001_03102_0000{i}' for i in range(1, 6)],
}
OUT.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)
sb = fits.getdata(f'{CR}/jwst_nirspec_superbias_0299.fits', 'SCI').astype(np.float32)
for name, files in EXPOSURES.items():
    for fs in files:
        out = OUT / f'{name}_{fs[-1]}.npz'
        if out.exists():
            continue
        p = TMP / f'{fs}.fits'
        try:
            urllib.request.urlretrieve(
                'https://mast.stsci.edu/api/v0.1/Download/file?uri='
                f'mast:JWST/product/{fs}_nrs1_uncal.fits',
                p,
            )
        except Exception as e:
            print('failed', fs, e, flush=True)
            continue
        h = fits.getheader(p)
        c = fits.getdata(p, 'SCI').astype(np.float32) - sb
        c -= np.median(c[:, :, [0, 1, 2, 29, 30, 31]], axis=2, keepdims=True)
        m = np.median(c[:, :, :, 16:336], axis=0)
        np.savez_compressed(
            out,
            m=m,
            tgroup=h.get('TGROUP', 0.226),
            nints=c.shape[0],
            yoffset=h.get('YOFFSET', np.nan),
            target=h.get('TARGPROP', ''),
        )
        p.unlink()
        r = (m[3] - m[0]) / 3
        i, j = np.unravel_index(np.argmax(r[6:27, 60:200]), (21, 140))
        print(
            f'{out.name}: {c.shape}, peak rate {r[6:27, 60:200].max():.0f} DN/group at row '
                f'{i + 6} col '
            f'{j + 60 + 16}, last read {m[-1, 6:27, 60:200].max():.0f}',
            flush=True,
        )
TMP.rmdir()
print('FETCH_SLOW_DONE')
