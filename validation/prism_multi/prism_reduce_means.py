"""Clipped-mean compact ramps of PRISM TSOs: as prism_reduce_ramps.py, but each block of
integrations is averaged after rejecting outliers (cosmic rays), since a median of 20 integrations is 25% noisier.
One uncal segment at a time is fetched, reduced and deleted.

  python prism_reduce_means.py <label> <exposure> [<exposure> ...]
Output: runs/prism_multi/means/ramps_<label>_<GGSAA>_<EEEEE>-segNNN.npz with the keys read by
prism_colsum_lc.load_blocks. Run from validation/.
"""

import sys
import shutil
import urllib.request
from pathlib import Path

import numpy as np
from astropy.io import fits
from astroquery.mast import MastMissions

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prism_reduce_ramps import ROWS, COLS, references, crop  # noqa: E402

TMP, OUT = Path('data/prism_multi_tmp'), Path('runs/prism_multi/means')
MIN_FREE, BLOCK, CLIP, CHUNK = 4e9, 20, 5.0, 200


def reduce_segment(path, out):
    header = fits.getheader(path)
    refs = references(header)
    bias = crop(refs['superbias'], 'SCI', header).astype(np.float32)
    bias_full = fits.getdata(refs['superbias'], 'SCI').astype(np.float32)
    if bias_full.shape != (header['SUBSIZE2'], header['SUBSIZE1']):
        r0, c0 = header['SUBSTRT2'] - 1, header['SUBSTRT1'] - 1
        bias_full = bias_full[r0 : r0 + header['SUBSIZE2'], c0 : c0 + header['SUBSIZE1']]
    background_rows = np.r_[0:5, 27:32]
    with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdul:
        sci = hdul['SCI']
        bzero = sci.header.get('BZERO', 0)
        n = sci.shape[0]
        first = header['INTSTART'] - 1
        times = hdul['INT_TIMES'].data
        starts = np.arange(0, n - BLOCK + 1, BLOCK)
        ramps, reject = [], 0
        for c0 in range(0, len(starts), CHUNK // BLOCK):
            s = starts[c0 : c0 + CHUNK // BLOCK]
            raw = np.asarray(sci.data[s[0] : s[-1] + BLOCK], dtype=np.float32) + bzero
            background = raw[:, :, background_rows] - bias_full[background_rows]
            raw = raw[:, :, ROWS, COLS] - bias
            raw -= np.median(background, axis=2, keepdims=True)[..., COLS]
            raw = raw.reshape(len(s), BLOCK, *raw.shape[1:])
            median = np.median(raw, axis=1, keepdims=True)
            mad = 1.4826 * np.median(np.abs(raw - median), axis=1, keepdims=True)
            good = np.abs(raw - median) < CLIP * np.maximum(mad, 5.0)
            reject += int((~good).sum())
            ramps.append((raw * good).sum(1) / np.maximum(good.sum(1), 1))
        number = times['integration_number']
        mid = times['int_mid_BJD_TDB']
    first_int = first + starts
    mid_time = np.array([np.mean(mid[(number > i) & (number <= i + BLOCK)]) for i in first_int])
    part = str(out).removesuffix('.npz') + '.part.npz'
    np.savez_compressed(
        part,
        ramps=np.concatenate(ramps),
        mid_time=mid_time,
        first_int=first_int,
        block=BLOCK,
        rows=np.arange(ROWS.start, ROWS.stop),
        cols=np.arange(COLS.start, COLS.stop),
        mask_dq=crop(refs['mask'], 'DQ', header),
    )
    Path(part).replace(out)
    print(f'saved {out}; rejected {reject} values', flush=True)


def main():
    label, exposures = sys.argv[1], sys.argv[2:]
    TMP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    mission = MastMissions(mission='jwst')
    for fs in exposures:
        names = sorted(
            {
                str(p['filename'])
                for p in mission.get_product_list(fs)
                if str(p['filename']).endswith('nrs1_uncal.fits')
            }
        )
        for name in names:
            seg = name.split('-')[1].split('_')[0]
            out = OUT / f'ramps_{label}_{fs[14:]}-{seg}.npz'
            if out.exists():
                continue
            if shutil.disk_usage('.').free < MIN_FREE:
                sys.exit(f'less than {MIN_FREE / 1e9:.0f} GB free; stopping before {name}')
            path = TMP / name
            urllib.request.urlretrieve(
                f'https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/{name}', path
            )
            reduce_segment(path, out)
            path.unlink()


if __name__ == '__main__':
    main()
