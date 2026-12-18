"""Blocks of TSO exposures for the blind transit test, slim (only what spill_flag_test.py reads), kept apart.

As prism_fetch_full.py (same reduction: superbias, blocks of 20 integrations with per-pixel outlier rejection,
background-row medians), but the per-integration quick-look arrays are dropped, and the products go to
runs/prism_multi/blind/ so that no training script (flow_law.visit_files) picks these visits up.
The uncal file is deleted after the reduction; a segment needs ~1 GB free while it is processed.
  python prism_multi/prism_fetch_blind.py <label> <exposure> [<exposure> ...]   (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/blind/full_<label>_<GGSAA>_<EEEEE>-segNNN.npz
"""
import os
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np

import prism_fetch_full as PF

OUT = Path('runs/prism_multi/blind')
MIN_FREE = 1.3e9
KEEP = ('blk', 'nrej', 'bgblk', 'mid_time', 'first_int', 'block', 'band', 'clip', 'superbias', 'mask_dq',
        'saturation', 'references', 'header')


def main():
    from astroquery.mast import MastMissions
    label, exposures = sys.argv[1], sys.argv[2:]
    OUT.mkdir(parents=True, exist_ok=True)
    PF.TMP.mkdir(parents=True, exist_ok=True)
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
                sys.exit(f'less than {MIN_FREE/1e9:.1f} GB free; stopping before {name}')
            path = PF.TMP/name
            tmp = PF.TMP/f'tmp_{label}_{seg}.npz'
            urllib.request.urlretrieve('https://mast.stsci.edu/api/v0.1/Download/file?uri='
                                       f'mast:JWST/product/{name}', path)
            try:
                PF.reduce(path, tmp)
            finally:
                path.unlink()
            z = np.load(tmp, allow_pickle=True)
            part = str(out).removesuffix('.npz') + '.part.npz'
            np.savez_compressed(part, **{k: z[k] for k in KEEP if k in z.files})
            os.replace(part, out)
            tmp.unlink()
            print('saved', out, flush=True)


if __name__ == '__main__':
    main()
