"""Quick look at the charge levels of a NIRSpec PRISM TSO (SUB512, NRS1) from one uncal segment.

Raw groups of the first integrations minus the superbias (by observation date), minus the median
of the background rows (0-4, 27-31) per integration, group and column. Prints, per column band,
the peak charge per group, the trace row, and how many pixels pass 50 kDN (near full well,
~55 kDN for WASP-39 b), and writes a json with the median ramps of the trace region.
  python prism_levels.py <uncal.fits> <out.json> [integrations (300)]
"""
import sys, json
from pathlib import Path
import numpy as np
from astropy.io import fits

CRDS = Path.home()/'crds_cache/references/jwst/nirspec'


def superbias(date):
    """SUB512 NRS1 superbias in use on that date (the two in the local CRDS cache)."""
    name = '0476' if date >= '2024-06-05' else '0299'
    return fits.getdata(CRDS/f'jwst_nirspec_superbias_{name}.fits', 'SCI').astype(np.float32)


def main():
    path, out = sys.argv[1:3]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    header = fits.getheader(path)
    science = fits.getheader(path, 'SCI')
    with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdul:
        bzero = hdul['SCI'].header.get('BZERO', 0)
        raw = np.asarray(hdul['SCI'].data[:n], dtype=np.float32) + bzero
    raw -= superbias(header['DATE-OBS'])[None, None]
    background = np.concatenate([raw[:, :, 0:5], raw[:, :, 27:32]], axis=2)
    raw -= np.median(background, axis=2, keepdims=True)
    x = np.median(raw, axis=0)                         # (groups, 32, 512)
    groups = x.shape[0]
    first = x[0]
    lit = np.nonzero(first.max(axis=0) > 300)[0]
    summary = {'file': Path(path).name, 'target': header['TARGPROP'], 'date': header['DATE-OBS'],
               'ngroups': groups, 'nints': header['NINTS'], 'tgroup': header['TGROUP'],
               'integrations_used': int(raw.shape[0]),
               'peak_first_group': float(first.max()),
               'peak_last_group': float(x[-1].max()),
               'pixels_last_above_50k': int((x[-1] > 5e4).sum()),
               'pixels_last_above_40k': int((x[-1] > 4e4).sum()),
               'pixels_last_above_20k': int((x[-1] > 2e4).sum()),
               'columns_above_300_dn_group0': [int(lit.min()), int(lit.max())] if lit.size else [],
               'subarray': science.get('SUBSTRT2', None)}
    print(json.dumps(summary, indent=1))
    print('column band: peak DN in group 0 / last group, row of peak (rows 8-23)')
    for c0 in range(0, 512, 32):
        band = x[:, 8:24, c0:c0 + 32]
        r, c = np.unravel_index(np.argmax(band[0]), band[0].shape)
        print(f'  {c0:3d}-{c0 + 31:3d}: {band[0].max():8.0f} {band[-1].max():8.0f}  row {r + 8}')
    rows = np.argmax(first, axis=0)
    summary['peak_row_per_column'] = rows.tolist()
    summary['first_group_max_per_column'] = first.max(axis=0).round(1).tolist()
    summary['last_group_max_per_column'] = x[-1].max(axis=0).round(1).tolist()
    Path(out).write_text(json.dumps(summary))


main()
