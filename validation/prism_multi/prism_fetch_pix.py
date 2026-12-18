"""Per-integration ramps of the bright trace pixels of a PRISM SUB512 TSO, for the spill measured from the noise.

prism_fetch_full.py keeps blocks of 20 integrations; averaging shrinks a source pixel's fluctuations as much as the
noise, so a slope measured on them is sqrt(20) less precise than on single integrations. Here, per NRS1 segment and
integration, the raw reads (uint16, lossless) of the trace rows (centre +- HALF) in the columns of the boxes whose
median-ramp peak passes 30 kDN (+-1 column), and the background-row median of those columns per group (the pipeline's
per-integration subtraction, as in prism_fetch_full.py; it removes the column-correlated 1/f noise that p and its row
neighbours share). X = raw + bzero - superbias - bg is the quantity of the 'full' blocks, integration by integration.
  python prism_multi/prism_fetch_pix.py <visit> <exposure | uncal.fits> [...]   (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/pix/pix_<visit>-segNNN.npz (raw, bg, rows, cols, superbias, int_mid, int_num, header)
"""
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np
from astropy.io import fits

import flow_law as FL
import pixel_boundary_compare as PC
import prism_fetch_full as PF
import transit_test_bestmodel as TB

OUT = Path('runs/prism_multi/pix')
HALF = 5
CHUNK = 500


def selection(v):
    """rows (subarray, 0-31) and columns to keep, from the visit's median ramp"""
    vf = FL.visit_files()
    Xmed, _ = FL.levels(v, vf)
    lit = np.where((Xmed[1] - Xmed[0]).sum(0) > 300)[0]
    bc = TB.box_cols(max(lit.min(), 16), min(lit.max(), 500))
    pk = Xmed[-1][:, bc].max((0, 2))
    cols = np.unique(np.clip(np.r_[bc[pk > 30e3].ravel() - 1, bc[pk > 30e3].ravel(), bc[pk > 30e3].ravel() + 1], 0,
                             511))
    cen = int(round(PC.centre(Xmed[1] - Xmed[0])))                    # subarray row of the trace centre
    rows = np.arange(cen - HALF, cen + HALF + 1)
    return rows, cols


def reduce(path, out, rows, cols):
    header = fits.getheader(path)
    assert header['SUBARRAY'] == 'SUB512' and header['DETECTOR'] == 'NRS1', path
    hh = {k: v for k, v in dict(header).items() if isinstance(v, (str, int, float))}
    import crds
    refs = crds.getreferences(hh, reftypes=['superbias'], observatory='jwst')
    SB = PF.subarray(fits.getdata(refs['superbias'], 'SCI'), header).astype(np.float32)
    with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdul:
        sci = hdul['SCI']
        bzero = sci.header.get('BZERO', 0)
        n, ng = sci.shape[:2]
        first = header['INTSTART'] - 1
        times = hdul['INT_TIMES'].data
        raw = np.zeros((n, ng, len(rows), len(cols)), np.uint16)
        bg = np.zeros((n, ng, len(cols)), np.float32)
        for i0 in range(0, n, CHUNK):
            i1 = min(i0 + CHUNK, n)
            D = np.asarray(sci.data[i0:i1])
            Xb = D[:, :, PF.BG][..., cols].astype(np.float32) + bzero - SB[PF.BG][:, cols]
            bg[i0:i1] = np.median(Xb, axis=2)
            raw[i0:i1] = (D[:, :, rows][..., cols].astype(np.int32) + int(bzero)).astype(np.uint16)
            del D, Xb
            print(f'integrations {first + i0 + 1}-{first + i1} of {first + n}', flush=True)
    num = np.asarray(times['integration_number'])
    mid = np.asarray(times['int_mid_BJD_TDB'], float)
    sel = (num > first) & (num <= first + n)
    o = np.argsort(num[sel])
    int_num, int_mid = num[sel][o], mid[sel][o]
    assert len(int_num) == n and int_num[0] == first + 1, (len(int_num), n)
    part = str(out).removesuffix('.npz') + '.part.npz'
    np.savez(part, raw=raw, bg=bg, rows=rows, cols=cols, superbias=SB[rows][:, cols], int_mid=int_mid,
             int_num=int_num, header=json.dumps({k: header.get(k) for k in PF.KEYS}))
    os.replace(part, out)
    print('saved', out, flush=True)


def main():
    v, items = sys.argv[1], sys.argv[2:]
    OUT.mkdir(parents=True, exist_ok=True)
    rows, cols = selection(v)
    print(f'{v}: rows {rows[0]}-{rows[-1]}, {len(cols)} columns', flush=True)
    for it in items:
        if it.endswith('.fits'):
            seg = Path(it).name.split('-')[1].split('_')[0]
            out = OUT/f'pix_{v}-{seg}.npz'
            if not out.exists():
                reduce(Path(it), out, rows, cols)
            continue
        from astroquery.mast import MastMissions
        names = sorted({p['filename'] for p in MastMissions(mission='jwst').get_product_list(it)
                        if p['filename'].startswith(it) and p['filename'].endswith('_nrs1_uncal.fits')})
        PF.TMP.mkdir(parents=True, exist_ok=True)
        for name in names:
            seg = name.split('-')[1].split('_')[0]
            out = OUT/f'pix_{v}-{seg}.npz'
            if out.exists():
                print('  have', out, flush=True)
                continue
            if shutil.disk_usage('.').free < 2.0e9:
                sys.exit(f'less than 2 GB free; stopping before {name}')
            path = PF.TMP/name
            urllib.request.urlretrieve('https://mast.stsci.edu/api/v0.1/Download/file?uri='
                                       f'mast:JWST/product/{name}', path)
            try:
                reduce(path, out, rows, cols)
            finally:
                path.unlink()


if __name__ == '__main__':
    main()
