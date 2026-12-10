"""Full-frame products of a PRISM SUB512 TSO, to follow the reset level (bias) of group 1 in the science itself.

prism_reduce_ramps.py keeps rows 8-23 and columns 16-335, after subtracting from every integration, group and
column the median of the background rows; the reset level of each row is no longer visible there. Here nothing
is cropped and only the CRDS superbias is subtracted, so the reset level can be followed in the columns without
light, integration by integration, at the cadence and in the epoch of the science. Per NRS1 segment:

- ``blk`` (blocks, groups, 32, 512) float32: per pixel, the mean over each block of BIN integrations of
  raw - superbias, leaving out the integrations whose ramp has an outlier in that pixel (any gain more than CLIP
  robust sigmas from the block median, after the pipeline's per-integration background-row subtraction; mostly
  cosmic rays). ``nrej`` (blocks, 32, 512) uint8: integrations left out per pixel;
- ``bgblk`` (blocks, groups, 512) float32: block mean of the background-row median of each column (rows 0-4,
  27-31; the pipeline's per-integration subtraction), so blk - bgblk[:, :, None] is the pipeline's quantity;
- ``intq`` (integrations, 3, 32, 32) float32: per integration, the median over each band of 16 columns, row by
  row, of X1 - SB (reset level and light), X2 - X1 (light only) and Xlast - X1 (light, to find the lit bands);
- ``intbg`` (integrations, 2, 512) float32: per integration, the background-row median of each column for
  X1 - SB and X2 - SB;
- ``int_mid``, ``int_num``: BJD_TDB mid-time and number of each integration; ``mid_time``, ``first_int``: the
  blocks, the same as prism_reduce_ramps.py's; superbias, mask DQ, saturation of the subarray; reference names.
The uncal file is deleted after the reduction (1-3 GB each; one at a time).
  python prism_multi/prism_fetch_full.py <label> <exposure> [<exposure> ...]   (from validation/)
  python prism_multi/prism_fetch_full.py --file <uncal.fits> <out.npz>          (a file already on disk)
Output: runs/prism_multi/full/full_<label>_<GGSAA>_<EEEEE>-segNNN.npz
"""
import json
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

OUT = Path('runs/prism_multi/full')
TMP = Path('data/prism_multi_tmp')
BIN, CHUNK, CLIP, BAND = 20, 200, 6.0, 16                      # CHUNK a multiple of BIN
BG = np.r_[0:5, 27:32]
MIN_FREE = 3e9
KEYS = ('TARGPROP', 'DATE-OBS', 'TIME-OBS', 'PROGRAM', 'OBSERVTN', 'NGROUPS', 'NINTS', 'TGROUP', 'TFRAME',
        'READPATT', 'SUBARRAY', 'SUBSTRT1', 'SUBSTRT2', 'EXSEGNUM', 'INTSTART', 'INTEND', 'EXPSTART')


def subarray(image, header, ref_header=None):
    """Cut the science subarray out of a reference image; ref_header gives the reference's own origin (the
    saturation file covers rows 895-1154 only, SUBSTRT2 = 895)."""
    if image.shape[-2:] != (header['SUBSIZE2'], header['SUBSIZE1']):
        rs, cs = (ref_header.get('SUBSTRT2', 1), ref_header.get('SUBSTRT1', 1)) if ref_header is not None else (1, 1)
        r0, c0 = header['SUBSTRT2'] - rs, header['SUBSTRT1'] - cs
        image = image[..., r0:r0 + header['SUBSIZE2'], c0:c0 + header['SUBSIZE1']]
    return image


def reduce(path, out):
    header = fits.getheader(path)
    assert header['SUBARRAY'] == 'SUB512' and header['DETECTOR'] == 'NRS1', path
    hh = {k: v for k, v in dict(header).items() if isinstance(v, (str, int, float))}
    refs = crds.getreferences(hh, reftypes=['superbias', 'mask', 'saturation'], observatory='jwst')
    SB = subarray(fits.getdata(refs['superbias'], 'SCI'), header).astype(np.float32)
    ny, nx = SB.shape
    with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdul:
        sci = hdul['SCI']
        bzero = sci.header.get('BZERO', 0)
        n, ng = sci.shape[:2]
        first = header['INTSTART'] - 1                         # integration number of index 0, minus 1
        times = hdul['INT_TIMES'].data
        nb = n//BIN
        blk = np.zeros((nb, ng, ny, nx), np.float32)
        nrej = np.zeros((nb, ny, nx), np.uint8)
        bgblk = np.zeros((nb, ng, nx), np.float32)
        intq = np.zeros((n, 3, ny, nx//BAND), np.float32)
        intbg = np.zeros((n, 2, nx), np.float32)
        for i0 in range(0, n, CHUNK):
            i1 = min(i0 + CHUNK, n)
            m = i1 - i0
            X = np.asarray(sci.data[i0:i1], dtype=np.float32) + bzero
            X -= SB
            bg = np.median(X[:, :, BG], axis=2)                 # (m, ng, nx)
            q = np.stack([X[:, 0], X[:, 1] - X[:, 0], X[:, -1] - X[:, 0]], 1)
            intq[i0:i1] = np.median(q.reshape(m, 3, ny, nx//BAND, BAND), axis=-1)
            intbg[i0:i1] = bg[:, :2]
            del q
            kb = m//BIN
            if kb:
                b0 = i0//BIN
                Xb = X[:kb*BIN].reshape(kb, BIN, ng, ny, nx)
                G = np.diff(Xb - bg[:kb*BIN].reshape(kb, BIN, ng, 1, nx), axis=2, prepend=0)
                med = np.median(G, axis=1, keepdims=True)
                G = np.abs(G - med)
                s = np.maximum(1.4826*np.median(G, axis=1, keepdims=True), 3.0)
                bad = (G > CLIP*s).any(axis=2)                  # (kb, BIN, ny, nx)
                del G, med, s
                w = (~bad).astype(np.float32)
                nw = w.sum(1)
                blk[b0:b0 + kb] = (Xb*w[:, :, None]).sum(1)/np.maximum(nw, 1)[:, None]
                nrej[b0:b0 + kb] = (BIN - nw).astype(np.uint8)
                bgblk[b0:b0 + kb] = bg[:kb*BIN].reshape(kb, BIN, ng, nx).mean(1)
            print(f'integrations {first + i0 + 1}-{first + i1} of {first + n}', flush=True)
    num = np.asarray(times['integration_number'])
    mid = np.asarray(times['int_mid_BJD_TDB'], float)
    sel = (num > first) & (num <= first + n)
    o = np.argsort(num[sel])
    int_num, int_mid = num[sel][o], mid[sel][o]
    assert len(int_num) == n and int_num[0] == first + 1, (len(int_num), n)
    first_int = first + np.arange(nb)*BIN
    part = str(out).removesuffix('.npz') + '.part.npz'
    np.savez_compressed(part, blk=blk, nrej=nrej, bgblk=bgblk, intq=intq, intbg=intbg, int_mid=int_mid,
                        int_num=int_num, mid_time=int_mid[:nb*BIN].reshape(nb, BIN).mean(1), first_int=first_int,
                        block=BIN, band=BAND, clip=CLIP, superbias=SB,
                        mask_dq=subarray(fits.getdata(refs['mask'], 'DQ'), header),
                        saturation=subarray(fits.getdata(refs['saturation'], 'SCI'), header,
                                            fits.getheader(refs['saturation'])),
                        references=json.dumps({k: Path(v).name for k, v in refs.items()}),
                        header=json.dumps({k: header.get(k) for k in KEYS}))
    os.replace(part, out)
    print('saved', out, flush=True)


def fetch(label, exposures):
    from astroquery.mast import MastMissions
    TMP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    mission = MastMissions(mission='jwst')
    for fs in exposures:
        names = sorted({p['filename'] for p in mission.get_product_list(fs)
                        if p['filename'].startswith(fs) and p['filename'].endswith('_nrs1_uncal.fits')})
        print(fs, len(names), 'NRS1 segments', flush=True)
        for name in names:
            seg = name.split('-')[1].split('_')[0]
            out = OUT/f'full_{label}_{fs[14:]}-{seg}.npz'
            if out.exists():
                print('  have', out, flush=True)
                continue
            if shutil.disk_usage('.').free < MIN_FREE:
                sys.exit(f'less than {MIN_FREE/1e9:.0f} GB free; stopping before {name}')
            path = TMP/name
            urllib.request.urlretrieve('https://mast.stsci.edu/api/v0.1/Download/file?uri='
                                       f'mast:JWST/product/{name}', path)
            try:
                reduce(path, out)
            finally:
                path.unlink()


if __name__ == '__main__':
    if sys.argv[1] == '--file':
        reduce(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        fetch(sys.argv[1], sys.argv[2:])
