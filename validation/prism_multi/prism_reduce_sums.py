"""Compact column sums of a PRISM TSO, for visits where the full compact ramps would not fit on
disk: per block of integrations (clipped mean), every pixel through the lamp curve and the rows of the
trace added; each uncal segment is fetched, reduced and deleted.

  python prism_reduce_sums.py <label> <exposure> [<exposure> ...]
Output: runs/prism_multi/sums/sums_<label>_<GGSAA>_<EEEEE>-segNNN.npz: sums (blocks, reads, cols),
med (reads, rows, cols; median of the blocks, raw counts), mid_time, first_int, rows, cols.
Run from validation/.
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
import prism_colsum_lc as C  # noqa: E402

TMP, OUT = Path('data/prism_multi_tmp'), Path('runs/prism_multi/sums')
MIN_FREE, BLOCK, CLIP, CHUNK, HALF_ROWS = 3.5e9, 20, 5.0, 200, 5


def reduce_segment(path, out, linearise):
    header = fits.getheader(path)
    refs = references(header)
    bias = crop(refs['superbias'], 'SCI', header).astype(np.float32)
    bias_full = fits.getdata(refs['superbias'], 'SCI').astype(np.float32)
    if bias_full.shape != (header['SUBSIZE2'], header['SUBSIZE1']):
        r0, c0 = header['SUBSTRT2'] - 1, header['SUBSTRT1'] - 1
        bias_full = bias_full[r0 : r0 + header['SUBSIZE2'], c0 : c0 + header['SUBSIZE1']]
    rows, cols = np.arange(ROWS.start, ROWS.stop), np.arange(COLS.start, COLS.stop)
    background_rows = np.r_[0:5, 27:32]
    with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdul:
        sci = hdul['SCI']
        bzero = sci.header.get('BZERO', 0)
        n = sci.shape[0]
        first = header['INTSTART'] - 1
        times = hdul['INT_TIMES'].data
        starts = np.arange(0, n - BLOCK + 1, BLOCK)
        sums, meds, center = [], [], None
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
            mean = (raw * good).sum(1) / np.maximum(good.sum(1), 1)
            for r, c in C.HOT:
                if r in rows and c in cols:
                    i, j = list(rows).index(r), list(cols).index(c)
                    mean[:, :, i, j] = 0.5 * (mean[:, :, i, j - 1] + mean[:, :, i, j + 1])
            if center is None:
                prof = np.median(mean[:, 0][:, :, (cols > 80) & (cols < 200)], axis=(0, 2))
                center = int(rows[np.argmax(prof)])
            rsel = np.abs(rows - center) <= HALF_ROWS
            sums.append(linearise(mean)[:, :, rsel].sum(2).astype(np.float32))
            meds.append(mean)
        number = times['integration_number']
        mid = times['int_mid_BJD_TDB']
    first_int = first + starts
    mid_time = np.array([np.mean(mid[(number > i) & (number <= i + BLOCK)]) for i in first_int])
    med = np.median(np.concatenate(meds), axis=0)
    part = str(out).removesuffix('.npz') + '.part.npz'
    np.savez_compressed(
        part,
        sums=np.concatenate(sums),
        med=med.astype(np.float32),
        mid_time=mid_time,
        first_int=first_int,
        rows=rows,
        cols=cols,
        center=center,
        block=BLOCK,
        ngroups=header['NGROUPS'],
    )
    Path(part).replace(out)


def main():
    label, exposures = sys.argv[1], sys.argv[2:]
    TMP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    mission = MastMissions(mission='jwst')
    linearise = C.own_curve('lamp')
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
            out = OUT / f'sums_{label}_{fs[2:13]}_{fs[14:]}-{seg}.npz'
            if out.exists():
                continue
            if shutil.disk_usage('.').free < MIN_FREE:
                sys.exit(f'less than {MIN_FREE / 1e9:.1f} GB free; stopping before {name}')
            path = TMP / name
            urllib.request.urlretrieve(
                f'https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/{name}', path
            )
            reduce_segment(path, out, linearise)
            path.unlink()
            print('saved', out, flush=True)


if __name__ == '__main__':
    main()
