"""Compact ramps of a NIRSpec PRISM TSO (SUB512, NRS1) for detector modelling across targets.

From each uncal segment: raw groups minus the CRDS superbias, minus the median of the background
rows (0-4, 27-31) per integration, group and column (bias and 1/f), cropped to rows ROWS and
columns COLS of the subarray, then the median over consecutive blocks of BIN integrations
(removes cosmic rays; all groups are kept, also those past full well). Saved per segment:

- ``ramps`` (blocks, groups, rows, columns) float32, the block medians;
- ``spread`` (blocks, groups, rows, columns) float16, 1.4826 x median absolute deviation per
  block (noise and cosmic-ray check);
- ``mid_time`` (blocks,) BJD_TDB mid-times of the blocks (INT_TIMES), ``first_int`` (blocks,);
- the CRDS mask DQ and saturation thresholds of the crop, the reference file names, headers.

  python prism_reduce_ramps.py <uncal.fits> <out.npz> [BIN (20)]
"""
import sys, os, json
from pathlib import Path
import numpy as np
from astropy.io import fits

os.environ.setdefault('CRDS_PATH', str(Path.home()/'crds_cache'))
os.environ.setdefault('CRDS_SERVER_URL', 'https://jwst-crds.stsci.edu')
import crds                                                    # noqa: E402

ROWS, COLS = slice(8, 24), slice(16, 336)
CHUNK = 200                                                    # integrations read at once


def references(header):
    """Paths of the CRDS superbias, mask and saturation for this exposure."""
    h = {k: v for k, v in dict(header).items() if isinstance(v, (str, int, float))}
    return crds.getreferences(h, reftypes=['superbias', 'mask', 'saturation'],
                              observatory='jwst')


def crop(path, extension, header):
    """Reference image cut to the subarray and then to ROWS, COLS."""
    image = fits.getdata(path, extension)
    if image.shape[-2:] != (header['SUBSIZE2'], header['SUBSIZE1']):
        r0, c0 = header['SUBSTRT2'] - 1, header['SUBSTRT1'] - 1
        image = image[..., r0:r0 + header['SUBSIZE2'], c0:c0 + header['SUBSIZE1']]
    return image[..., ROWS, COLS]


def main():
    path, out = sys.argv[1:3]
    block = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    header = fits.getheader(path)
    refs = references(header)
    bias = crop(refs['superbias'], 'SCI', header).astype(np.float32)
    bias_full = fits.getdata(refs['superbias'], 'SCI').astype(np.float32)
    if bias_full.shape != (header['SUBSIZE2'], header['SUBSIZE1']):
        r0, c0 = header['SUBSTRT2'] - 1, header['SUBSTRT1'] - 1
        bias_full = bias_full[r0:r0 + header['SUBSIZE2'], c0:c0 + header['SUBSIZE1']]
    background_rows = np.r_[0:5, 27:32]
    with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdul:
        sci = hdul['SCI']
        bzero = sci.header.get('BZERO', 0)
        n = sci.shape[0]
        first = header['INTSTART'] - 1                         # integration number of index 0
        times = hdul['INT_TIMES'].data
        starts = np.arange(0, n - block + 1, block)
        ramps, spread = [], []
        for c0 in range(0, len(starts), CHUNK//block):
            s = starts[c0:c0 + CHUNK//block]
            raw = np.asarray(sci.data[s[0]:s[-1] + block], dtype=np.float32) + bzero
            background = raw[:, :, background_rows] - bias_full[background_rows]
            raw = raw[:, :, ROWS, COLS] - bias
            raw -= np.median(background, axis=2, keepdims=True)[..., COLS]
            raw = raw.reshape(len(s), block, *raw.shape[1:])
            median = np.median(raw, axis=1)
            ramps.append(median)
            spread.append((1.4826*np.median(np.abs(raw - median[:, None]), axis=1))
                          .astype(np.float16))
            print(f'integrations {first + s[0]}-{first + s[-1] + block - 1} of {first + n - 1}',
                  flush=True)
    number = times['integration_number']
    mid = times['int_mid_BJD_TDB']
    first_int = first + starts
    mid_time = np.array([np.mean(mid[(number > i) & (number <= i + block)]) for i in first_int])
    keys = ('TARGPROP', 'DATE-OBS', 'PROGRAM', 'OBSERVTN', 'NGROUPS', 'NINTS', 'TGROUP',
            'READPATT', 'SUBARRAY', 'SUBSTRT1', 'SUBSTRT2', 'EXSEGNUM', 'INTSTART', 'INTEND')
    part = str(out).removesuffix('.npz') + '.part.npz'           # complete files only
    np.savez_compressed(part, ramps=np.concatenate(ramps), spread=np.concatenate(spread),
                        mid_time=mid_time, first_int=first_int, block=block,
                        rows=np.arange(ROWS.start, ROWS.stop),
                        cols=np.arange(COLS.start, COLS.stop),
                        mask_dq=crop(refs['mask'], 'DQ', header),
                        saturation=crop(refs['saturation'], 'SCI', header),
                        references=json.dumps({k: Path(v).name for k, v in refs.items()}),
                        header=json.dumps({k: header.get(k) for k in keys}))
    os.replace(part, out)
    print('saved', out, flush=True)


if __name__ == '__main__':
    main()
