"""Transit test of the calibration-limit reference file's rule for pixels without a measured clamp (CRDS / factor).

Intuition. A limit set too close to a pixel's clamp keeps group differences in which the pixel is already filling, and
the transit depth of its column moves (saturation_cut.py part E: -60 to -400 ppm within 1 kDN of the clamp). The file
predicts the clamp of a pixel no star has filled as CRDS saturation / factor. Here every visit is held out: its
pixels' clamps come from the OTHER visits only, the factor is refitted on those, and the pixels only this visit fills
get the predicted clamp. The depth of every bright 3-column box is compared with its depth for limits 12 kDN below
the clamp (far from any fill), fitted on the difference series so the shared noise cancels (as part E).

Limits compared (raw DN, each minus nothing further; a read at or above the limit flags the pixel from that group on):
  constant     clamp - 2 kDN where measured in other visits, else 58.99 kDN (the previous file)
  factor       clamp - 2 kDN where measured in other visits, else min(CRDS / f, 65535) - 2 kDN (the file's rule)
  predicted    min(CRDS / f, 65535) - 2 kDN for every pixel (as if none had been measured)
  shipped      the file as written (this visit's own clamps included)
  CRDS         the CRDS saturation value
Flags: own (the pixel), grow (3x3), box (the whole 3-column box). Response: curve + model redistribution.
  python prism_multi/calibration_limit_transit_test.py [visit ...]   (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/calibration_limit_transit_test.txt, .npz
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tests'))
import _support  # noqa: E402,F401
import flow_law as FL  # noqa: E402
import saturation_cut as S  # noqa: E402
import transit_test_bestmodel as TB  # noqa: E402
from transitspectroscopy.core.calibration_limit import clamp_factor  # noqa: E402

MARGIN, ADC, CONSTANT, NO_SAT_CHECK = 2e3, 65535.0, 58990.0, 2097152
FILE = Path('runs/prism_multi/ref/prism_nrs1_calibration_limit.fits')
VARIANTS = ('constant', 'factor', 'predicted', 'shipped', 'CRDS')
log = S.log


def cutout(path, ext, f):
    """rows FL.RW x 512 columns of a saturation-type reference, for the visit file f"""
    h = json.loads(str(np.load(f, allow_pickle=True)['header']))
    with fits.open(path) as hs:
        r0 = int(h['SUBSTRT2']) - int(hs[0].header['SUBSTRT2'])
        c0 = int(h['SUBSTRT1']) - int(hs[0].header['SUBSTRT1'])
        return hs[ext].data[r0:r0 + 32, c0:c0 + 512][FL.RW]


def main(visits):
    vf = FL.visit_files()
    resp = S.RESP['curve<50']
    res, used = {}, {}
    for v in visits:
        Xmed, _ = FL.levels(v, vf)
        R, _ = FL.median_ramp(vf[v])
        crds, sb, name = S.sat_cutout(vf[v][0])
        nocheck = (cutout(S.CRDS/name, 'DQ', vf[v][0]) & NO_SAT_CHECK) != 0
        raw = R + sb[None]
        cm = S.clamp_map('trappist1' if v.startswith('trappist1') else v)   # clamps from the other visits
        known = np.isfinite(cm)
        f, fit = clamp_factor(np.where(nocheck, np.nan, crds), cm)
        pred = np.where(nocheck, ADC + MARGIN, np.minimum(crds/f, ADC))   # no check: never flagged, as CRDS
        lim = {'reference': np.where(known, cm, S.CLAMP_DEFAULT) - 12e3,
               'constant': np.where(known, cm - MARGIN, CONSTANT),
               'factor': np.where(known, cm, pred) - MARGIN,
               'predicted': pred - MARGIN,
               'shipped': cutout(FILE, 'SCI', vf[v][0]).astype(float),
               'CRDS': crds}
        bad = TB.bad_mask(Xmed)
        lit = np.where((Xmed[1] - Xmed[0]).sum(0) > 300)[0]
        bc = TB.box_cols(max(lit.min(), 16), min(lit.max(), 500))
        pk = Xmed[-1][:, bc].max((0, 2))
        hi = np.where(pk > 30e3)[0]
        top = raw.max(0)
        own = S.clamp_map('none of them')                              # all visits: this visit's own clamps too
        new = np.isfinite(own) & ~known                                # pixels only this visit fills
        log(f'{v}: factor from the other visits {f:.5f} +- {fit["error"]:.5f} ({fit["n_used"]} of '
            f'{fit["n_measured"]} pixels); pixels only this visit fills: {new.sum()}'
            + (f'; there, limit minus own clamp (kDN): constant median {np.median((lim["constant"] - own)[new])/1e3:+.2f}'
               f' (max {np.max((lim["constant"] - own)[new])/1e3:+.2f}), factor median '
               f'{np.median((lim["factor"] - own)[new])/1e3:+.2f} (max {np.max((lim["factor"] - own)[new])/1e3:+.2f}; '
               f'within 1 kDN of the clamp: {(new & (lim["factor"] - own > -1e3)).sum()})' if new.any() else ''))
        nkeep = {}
        for k, L in lim.items():
            n = np.maximum(np.cumprod(raw[1:] < L[None], axis=0).sum(0), 1)
            nbox = n.copy()
            nbox[:, bc.ravel()] = np.repeat(n[:, bc].min((0, 2))[:, None], 3, 1).ravel()[None]
            nkeep[('own', k)], nkeep[('grow', k)], nkeep[('box', k)] = n, np.maximum(S.grow(n), 1), nbox
            used[(v, k)] = (int((top >= L).sum()), 0)
        log('  pixels reaching their limit: ' + ', '.join(f'{k} {used[(v, k)][0]}' for k in VARIANTS)
            + '; pixels whose kept group differences differ from "factor": '
            + ', '.join(f'{k} {int((nkeep[("own", k)] != nkeep[("own", "factor")]).sum())}' for k in VARIANTS))
        XX, tt = [], []
        for i, fn in enumerate(sorted(glob.glob(f'runs/prism_multi/full/full_{v}_*-seg*.npz'))):
            z = np.load(fn)
            Rb = (z['blk'] - z['bgblk'][:, :, None])[:, :, FL.RW]
            Rb = Rb[TB.SKIP:] if i == 0 else Rb
            XX.append(TB.fix(Rb - Rb[:, :1] + (Rb[:, 1:2] - Rb[:, :1]), bad[None, None]).astype(np.float32))
            tt.append(z['mid_time'][TB.SKIP:] if i == 0 else z['mid_time'])
            del Rb
        X = np.concatenate(XX)
        del XX
        t = np.concatenate(tt)
        t = (t - t[0])*24
        dY = np.diff(resp(X), axis=1)
        white = dY.sum((1, 2))[:, bc[pk < 25e3].ravel()].sum(1)
        intr = TB.transit_flags(t, white)
        s = median_filter(white, 7, mode='nearest')
        base = np.polyval(np.polyfit(t[~intr], s[~intr], 1), t)
        shape = 1 - s/base
        shape = np.where(intr | (shape > 0.3*shape[intr].mean()), shape, 0)
        shape /= np.median(shape[intr])
        deep = shape > 0.8
        cin = S.redistribution(np.median(X[deep], 0).astype(float))
        cout = S.redistribution(np.median(X[~intr], 0).astype(float))
        sin = shape[deep].mean()
        del X
        A = np.stack([np.ones_like(t), t - t.mean(), shape], -1)
        P = np.linalg.pinv(A)
        Ainv = np.linalg.inv(A.T @ A)[2, 2]
        dY -= (cout[None] + (shape/sin)[:, None, None, None]*(cin - cout)[None]).astype(np.float32)
        for sch in ('own', 'grow', 'box'):
            Fb = {k: S.pixel_rates(dY, nkeep[(sch, k)]).sum(1)[:, bc].sum(-1)[:, hi] for k in lim}
            ref = Fb['reference']/Fb['reference'].mean(0)
            for k in VARIANTS:
                y = Fb[k]/Fb[k].mean(0) - ref
                p = P @ y
                e = y - A @ p
                res[(v, sch, k)] = (-p[2], np.sqrt(Ainv*(e**2).sum(0)/(len(t) - 3)), bc[hi, 1])
        del dY
    groups = {'TRAPPIST-1': [v for v in visits if v.startswith('trappist1')],
              'WASP-39': [v for v in visits if v == 'wasp39']}
    log('\n=== depth(limit) - depth(limit 12 kDN below the clamp), boxes peaking above 30 kDN (ppm): weighted mean '
        '+- error [largest |box| value] ===')
    out = {}
    for sch in ('own', 'grow', 'box'):
        for g, vv in groups.items():
            if not vv:
                continue
            row = []
            for k in VARIANTS:
                d = np.concatenate([res[(v, sch, k)][0] for v in vv])
                e = np.concatenate([res[(v, sch, k)][1] for v in vv])
                ok = e > 0                                             # boxes whose flags differ from the reference
                if not ok.any():
                    row.append((0.0, 0.0, 0.0, 0))
                    continue
                w = 1/e[ok]**2
                row.append(((d[ok]*w).sum()/w.sum(), 1/np.sqrt(w.sum()), np.abs(d[ok]).max(), int(ok.sum())))
                out[f'{sch}|{g}|{k}'] = np.stack([d, e])
            log(f'{sch:4s} {g:11s} ' + '  '.join(f'{k}: {m*1e6:+5.0f}+-{s_*1e6:2.0f} [{mx*1e6:4.0f}; {nb} boxes]'
                                                   for k, (m, s_, mx, nb) in zip(VARIANTS, row)))
    log('\n=== factor minus constant, and factor minus shipped, per box (ppm): boxes where the flags differ ===')
    for sch in ('own', 'box'):
        for v in visits:
            for other in ('constant', 'shipped', 'CRDS'):
                d = (res[(v, sch, 'factor')][0] - res[(v, sch, other)][0])*1e6
                cols = res[(v, sch, 'factor')][2]
                j = np.where(np.abs(d) > 1e-6)[0]
                log(f'{sch:4s} {v:20s} factor - {other:8s}: {len(j)} boxes differ'
                    + (f'; median {np.median(d[j]):+.0f}, range {d[j].min():+.0f} to {d[j].max():+.0f}; columns '
                       f'{list(cols[j][:12])}' if len(j) else ''))
    np.savez(S.OUT/'calibration_limit_transit_test.npz', **out)
    (S.OUT/'calibration_limit_transit_test.txt').write_text('\n'.join(S.lines) + '\n')


if __name__ == '__main__':
    main([a for a in sys.argv[1:]] or TB.VISITS)
