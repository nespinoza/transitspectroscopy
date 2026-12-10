"""Whole-subarray block ramps of PRISM SUB512 TSOs: every row and column, for the response curve across targets.

prism_reduce_ramps.py kept rows 8-23 and columns 16-335 only, so box sums of those products lose the outer rows
of the trace. prism_fetch_full.py keeps everything but also stores per-integration band products (2 GB for six
visits). Here, per NRS1 segment, only what the curve needs, for all 32 x 512 pixels:

- ``blk`` (blocks, groups, 32, 512) float32: per pixel, the mean over each block of BIN integrations of
  raw - superbias, leaving out the integrations whose ramp has an outlier in that pixel (any gain more than CLIP
  robust sigmas from the block median, after the per-integration background-row subtraction; cosmic rays), as
  prism_fetch_full.py. ``nrej`` (blocks, 32, 512) uint8: integrations left out per pixel;
- ``bgblk`` (blocks, groups, 512) float32: block mean of the background-row median (rows 0-4, 27-31) of each
  column, so blk - bgblk[:, :, None] is the background-subtracted ramp;
- ``mid_time``, ``first_int`` of the blocks; superbias, mask DQ, saturation; reference names; header.
The uncal file is deleted after the reduction.
  python prism_multi/prism_fetch_frame.py <label> <BIN> <exposure> [<exposure> ...]   (from validation/)
Output: runs/prism_multi/frame/frame_<label>_<GGSAA>_<EEEEE>-segNNN.npz
"""
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from astropy.io import fits

os.environ.setdefault('CRDS_PATH', str(Path.home()/'crds_cache'))
os.environ.setdefault('CRDS_SERVER_URL', 'https://jwst-crds.stsci.edu')
import crds                                                    # noqa: E402

OUT = Path('runs/prism_multi/frame')
TMP = Path('data/prism_multi_tmp')
CLIP = 6.0
BG = np.r_[0:5, 27:32]
MIN_FREE = 2.2e9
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


def reduce(path, out, BIN):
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
        first = header['INTSTART'] - 1
        times = hdul['INT_TIMES'].data
        nb = n//BIN
        blk = np.zeros((nb, ng, ny, nx), np.float32)
        nrej = np.zeros((nb, ny, nx), np.uint8)
        bgblk = np.zeros((nb, ng, nx), np.float32)
        for b in range(nb):                                    # one block at a time (8 GB machine)
            X = np.asarray(sci.data[b*BIN:(b + 1)*BIN], dtype=np.float32) + bzero
            X -= SB
            bg = np.median(X[:, :, BG], axis=2)                 # (BIN, ng, nx)
            G = np.diff(X - bg[:, :, None], axis=1, prepend=0)
            med = np.median(G, axis=0, keepdims=True)
            G = np.abs(G - med)
            s = np.maximum(1.4826*np.median(G, axis=0, keepdims=True), 3.0)
            bad = (G > CLIP*s).any(axis=1)                      # (BIN, ny, nx)
            del G, med, s
            w = (~bad).astype(np.float32)
            nw = w.sum(0)
            blk[b] = (X*w[:, None]).sum(0)/np.maximum(nw, 1)[None]
            nrej[b] = (BIN - nw).astype(np.uint8)
            bgblk[b] = bg.mean(0)
            del X, w, bad
            if b % 10 == 0:
                print(f'block {b + 1} of {nb}', flush=True)
    num = np.asarray(times['integration_number'])
    mid = np.asarray(times['int_mid_BJD_TDB'], float)
    sel = (num > first) & (num <= first + n)
    o = np.argsort(num[sel])
    int_num, int_mid = num[sel][o], mid[sel][o]
    assert len(int_num) == n and int_num[0] == first + 1, (len(int_num), n)
    part = str(out).removesuffix('.npz') + '.part.npz'
    np.savez_compressed(part, blk=blk, nrej=nrej, bgblk=bgblk,
                        mid_time=int_mid[:nb*BIN].reshape(nb, BIN).mean(1), first_int=first + np.arange(nb)*BIN,
                        block=BIN, clip=CLIP, superbias=SB,
                        mask_dq=subarray(fits.getdata(refs['mask'], 'DQ'), header),
                        saturation=subarray(fits.getdata(refs['saturation'], 'SCI'), header,
                                            fits.getheader(refs['saturation'])),
                        references=json.dumps({k: Path(v).name for k, v in refs.items()}),
                        header=json.dumps({k: header.get(k) for k in KEYS}))
    os.replace(part, out)
    print('saved', out, flush=True)


def fetch(label, BIN, exposures):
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
            out = OUT/f'frame_{label}_{fs[14:]}-{seg}.npz'
            if out.exists():
                print('  have', out, flush=True)
                continue
            if shutil.disk_usage('.').free < MIN_FREE:
                sys.exit(f'less than {MIN_FREE/1e9:.1f} GB free; stopping before {name}')
            path = TMP/name
            t0 = time.time()
            urllib.request.urlretrieve('https://mast.stsci.edu/api/v0.1/Download/file?uri='
                                       f'mast:JWST/product/{name}', path)
            print(f'  downloaded {name} ({path.stat().st_size/1e9:.2f} GB, {time.time() - t0:.0f} s)', flush=True)
            try:
                reduce(path, out, BIN)
            finally:
                path.unlink()


if __name__ == '__main__':
    fetch(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
