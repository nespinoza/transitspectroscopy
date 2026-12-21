"""Write a NIRSpec NRS1 saturation-type reference file whose values are the PRISM calibration limit, not the clamp.

The limit of a pixel is the raw signal (DN, bias included, as the pipeline's saturation step compares) above which its
group differences can no longer be calibrated to <~10-20 ppm in a transit depth: its clamp minus 2 kDN
(saturation_cut.py part E: box-flagged depths change by < 20 ppm for limits 2-12 kDN below the clamp, and by
-60 to -400 ppm within 1 kDN of it). The clamp is the highest raw level a pixel records once full.

- Pixels a star has filled (part A: 230 pixels of SUB512, median over visits): the measured clamp.
- Every other pixel of the file: the CRDS saturation value divided by a factor. At the measured pixels the CRDS value
  is a fixed fraction of the clamp for most of them (core.calibration_limit.clamp_factor: a line through the origin
  fitted to the pixels that follow it most tightly), so CRDS / factor predicts the clamp.
  The predicted clamp is capped at the ADC range (65535), which the recorded signal cannot pass.
- Pixels CRDS marks NO_SAT_CHECK (65535): kept as in CRDS, with its DQ.
Caveat: the factor is measured in the BOTS region of the detector (rows ~953-986, columns >~ 768), where the CRDS
thresholds sit ~2.4 kDN lower than in the rest of the file; outside it the factor is untested.
Same layout as the CRDS file (rows 895-1154, 2048 columns), so it serves every NRS1 window mode as the CRDS file does.
  python prism_multi/make_calibration_limit_ref.py   (from validation/, PYTHONPATH=prism_multi; after saturation_cut.py A)
Output: runs/prism_multi/ref/prism_nrs1_calibration_limit.fits (SCI limit, DQ from CRDS, MEASURED_CLAMP image);
        runs/prism_multi/ref/prism_nrs1_calibration_limit_fit.npz (the regression, for the note's figures)
"""
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tests'))
import _support  # noqa: E402,F401  (this checkout as transitspectroscopy)
import flow_law as FL  # noqa: E402
import saturation_cut as S  # noqa: E402
from transitspectroscopy.core.calibration_limit import calibration_limit, clamp_factor  # noqa: E402
from transitspectroscopy.jwst_references import write_calibration_limit  # noqa: E402

MARGIN = 2e3
NO_SAT_CHECK = 2097152
ADC = 65535.0
OUT = Path('runs/prism_multi/ref')


def main():
    """built with the package's generic code (core.calibration_limit, jwst_references.write_calibration_limit)"""
    vf = FL.visit_files()
    z = np.load(S.OUT/'saturation_cut_A.npz')
    vis = list(z['vis'])
    zz = np.load(vf[vis[0]][0], allow_pickle=True)
    h = json.loads(str(zz['header']))
    name = json.loads(str(zz['references']))['saturation']
    clamp_sub = S.clamp_map('none of them')                             # all visits, rows FL.RW of SUB512
    with fits.open(S.CRDS/name) as hd:
        t_r0, t_c0 = int(hd[0].header['SUBSTRT2']) - 1, int(hd[0].header['SUBSTRT1']) - 1
        crds, dq = hd['SCI'].data.astype(float), hd['DQ'].data
    r0 = int(h['SUBSTRT2']) - 1 + int(FL.RW[0]) - t_r0
    c0 = int(h['SUBSTRT1']) - 1 - t_c0
    clamp = np.full(crds.shape, np.nan)                                 # the whole file
    clamp[r0:r0 + clamp_sub.shape[0], c0:c0 + clamp_sub.shape[1]] = clamp_sub
    nocheck = (dq & NO_SAT_CHECK) != 0
    factor, fit = clamp_factor(np.where(nocheck, np.nan, crds), clamp)
    predicted = np.where(nocheck, np.nan, np.minimum(crds/factor, ADC))   # a clamp cannot pass the ADC range
    limit, info = calibration_limit(clamp, margin=MARGIN, predicted=predicted)
    limit = np.where(nocheck & ~np.isfinite(clamp), np.nan, limit)      # NaN: the CRDS value (65535) stays
    info.pop('default')
    info['factor'] = factor
    f = OUT/'prism_nrs1_calibration_limit.fits'
    OUT.mkdir(parents=True, exist_ok=True)
    write_calibration_limit(f, limit, (t_r0, t_c0), S.CRDS/name, info=info, measured_clamps=clamp)
    with fits.open(f, mode='update') as hl:
        hl[0].header['DESCRIP'] = 'Calibration limit: clamp - 2 kDN (clamp: sky or CRDS/f)'
        hl[0].header['PEDIGREE'] = 'INFLIGHT 2022-07-01 2026-12-01'
    np.savez(OUT/'prism_nrs1_calibration_limit_fit.npz', factor=factor, error=fit['error'], scatter=fit['scatter'],
             used=fit['used'], clamp=clamp, margin=MARGIN)
    sci = fits.getdata(f, 'SCI').astype(float)
    m = np.isfinite(clamp)
    res = (crds - factor*clamp)[m]
    print(f'factor: CRDS = {factor:.5f} +- {fit["error"]:.5f} x clamp, from {fit["n_used"]} of {fit["n_measured"]} '
          f'measured pixels (scatter {fit["scatter"]:.0f} DN); dropped: {(~fit["used"][m]).sum()} '
          f'({(res[~fit["used"][m]] < 0).sum()} below the line)')
    pc = lambda a: '/'.join(f'{x:.0f}' for x in np.percentile(a, [1, 5, 50, 95, 99]))
    print(f'measured pixels: limit p1/5/50/95/99 {pc(sci[m])}; limit - CRDS {pc((sci - crds)[m])}')
    o = ~m & ~nocheck
    print(f'{o.sum()} other pixels: limit p1/5/50/95/99 {pc(sci[o])}; limit - CRDS {pc((sci - crds)[o])}; '
          f'{(nocheck & ~m).sum()} NO_SAT_CHECK pixels keep {np.unique(sci[nocheck & ~m])}')
    pm = (predicted - MARGIN - clamp)[m]                               # had these pixels not been measured
    print(f'check at measured pixels, predicted limit minus clamp: p1/5/50/95/99 {pc(pm)}; within 1 kDN of the clamp '
          f'or above: {np.mean(pm > -1e3)*100:.1f} %; above the clamp: {(pm > 0).sum()}')
    print(f'max limit {sci[~nocheck].max():.0f} (ADC range 65535)')


if __name__ == '__main__':
    main()
