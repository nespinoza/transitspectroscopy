"""Write a NIRSpec NRS1 saturation-type reference file whose values are the PRISM calibration limit, not the clamp.

The limit of a pixel is the raw signal (DN, bias included, as the pipeline's saturation step compares) above which its
group differences can no longer be calibrated to <~10-20 ppm in a transit depth: its measured clamp minus 2 kDN
(saturation_cut.py part E: box-flagged depths change by < 20 ppm for limits 2-12 kDN below the clamp, and by
-60 to -400 ppm within 1 kDN of it). Clamps are measured on the sky (part A: every pixel any star filled, median
over visits, repeatable to +-4 DN); elsewhere the CRDS value is kept (median 2.4 kDN below the measured clamps,
i.e. already about this limit). Same layout as the CRDS file (rows 895-1154, 2048 columns).
  python prism_multi/make_calibration_limit_ref.py   (from validation/, PYTHONPATH=prism_multi; after saturation_cut.py A)
Output: runs/prism_multi/ref/prism_nrs1_calibration_limit.fits (SCI limit, DQ from CRDS, MEASURED_CLAMP image)
"""
import json
from pathlib import Path

import numpy as np
from astropy.io import fits

import flow_law as FL
import saturation_cut as S

MARGIN = 2e3
OUT = Path('runs/prism_multi/ref')


def main():
    vf = FL.visit_files()
    z = np.load(S.OUT/'saturation_cut_A.npz')
    A, vis = z['A'], list(z['vis'])
    f0 = vf[vis[0]][0]
    zz = np.load(f0, allow_pickle=True)
    h = json.loads(str(zz['header']))
    name = json.loads(str(zz['references']))['saturation']
    hd = fits.open(S.CRDS/name)
    r0 = int(h['SUBSTRT2']) - int(hd[0].header['SUBSTRT2']) + FL.RW[0]
    c0 = int(h['SUBSTRT1']) - int(hd[0].header['SUBSTRT1'])
    clamp = S.clamp_map('none of them')                                 # all visits
    sci = hd['SCI'].data.astype(np.float32).copy()
    crds = sci.copy()
    meas = np.full_like(sci, np.nan)
    rr, cc = np.where(np.isfinite(clamp))
    sci[r0 + rr, c0 + cc] = clamp[rr, cc] - MARGIN
    meas[r0 + rr, c0 + cc] = clamp[rr, cc]
    hdr = hd[0].header.copy()
    hdr['DESCRIP'] = 'PRISM SUB512 calibration limit (clamp - 2 kDN where measured on sky)'
    hdr['PEDIGREE'] = 'INFLIGHT 2022-07-01 2026-12-01'
    hdr['AUTHOR'] = 'transitspectroscopy prism_multi'
    hdr['HISTORY'] = (f'Values: raw-DN limit above which group differences cannot be calibrated; not physical '
                      f'saturation. {len(rr)} pixels from on-sky clamps (saturation_cut.py A) minus {MARGIN:.0f} DN; '
                      f'others = {name}.')
    OUT.mkdir(parents=True, exist_ok=True)
    hl = fits.HDUList([fits.PrimaryHDU(header=hdr), fits.ImageHDU(sci, header=hd['SCI'].header, name='SCI'),
                       hd['DQ'].copy(), fits.ImageHDU(meas, name='MEASURED_CLAMP')]
                      + [x.copy() for x in hd[1:] if x.name not in ('SCI', 'DQ')])
    hl.writeto(OUT/'prism_nrs1_calibration_limit.fits', overwrite=True)
    d = sci[r0 + rr, c0 + cc] - crds[r0 + rr, c0 + cc]
    print(f'{len(rr)} pixels set from measured clamps (rows {rr.min() + FL.RW[0]}-{rr.max() + FL.RW[0]} of SUB512, '
          f'columns {cc.min()}-{cc.max()}); new - CRDS there: median {np.median(d):+.0f}, p5/p95 '
          f'{np.percentile(d, 5):+.0f}/{np.percentile(d, 95):+.0f} DN; limit p5/50/95 '
          + '/'.join(f'{x:.0f}' for x in np.percentile(sci[r0 + rr, c0 + cc], [5, 50, 95])))


if __name__ == '__main__':
    main()
