"""Does the charge-response model, trained on levels X = raw - superbias - (per column, per group) median of the
background rows 0-4 and 27-31, give the same answer on the levels the JWST pipeline hands the linearity step
(dq_init, saturation, superbias, refpix)? WASP-39 PRISM (held out of training), every STEP-th integration of its
four segments.
A. the levels themselves: pipeline minus ours, by group, row, column and time;
B. the corrected ramps: light of each column (rows 4-27, unflagged group differences) and the transit depth, with
   each set of levels through the same reference file.
  python prism_multi/refpix_levels_check.py [STEP]     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/pipeline/calib/refpix_levels_check.npz
"""
import glob
import logging
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault('CRDS_PATH', str(Path.home()/'crds_cache'))
os.environ.setdefault('CRDS_SERVER_URL', 'https://jwst-crds.stsci.edu')

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tests'))
import _support  # noqa: E402,F401
from jwst.dq_init import DQInitStep  # noqa: E402
from jwst.refpix import RefPixStep  # noqa: E402
from jwst.saturation import SaturationStep  # noqa: E402
from jwst.superbias import SuperBiasStep  # noqa: E402
from stdatamodels.jwst import datamodels as dm  # noqa: E402
from transitspectroscopy.core.charge_response import ChargeResponse  # noqa: E402
from transitspectroscopy.jwst_references import data_origin  # noqa: E402

REF = Path('runs/prism_multi/ref/prism_nrs1_sub512_charge_response.fits')
FILES = sorted(glob.glob('data/wasp39_prism/jw01366004001_04101_00001-seg00?_nrs1_uncal.fits'))
OUT = Path('runs/prism_multi/pipeline/calib/refpix_levels_check.npz')
BG = np.r_[0:5, 27:32]
ROWS = slice(4, 28)


def levels(path, step):
    """(pipeline levels, our levels, pixeldq, superbias name, origin) of every ``step``-th integration"""
    with dm.Level1bModel(path) as m:
        idx = np.arange(step//2, m.data.shape[0], step)
        raw = np.asarray(m.data[idx]).astype(np.float32)
        sub = dm.RampModel(data=raw.copy())
        sub.update(m)
        sub.meta.exposure.nints = len(idx)
        t = np.asarray(m.int_times['int_mid_BJD_TDB'], float)[idx]
    r = DQInitStep.call(sub)
    r = SaturationStep.call(r)
    r = SuperBiasStep.call(r)
    sbname = r.meta.ref_file.superbias.name
    sb_applied = raw - np.asarray(r.data, dtype=np.float32)        # what the step subtracted (per pixel)
    SB = np.median(sb_applied.reshape(-1, *raw.shape[-2:]), axis=0)
    assert np.abs(sb_applied - SB).max() < 1e-2
    ours = raw - SB
    ours = ours - np.median(ours[:, :, BG], axis=2, keepdims=True)
    r = RefPixStep.call(r)
    print(f'{Path(path).name}: {len(idx)} integrations; superbias {sbname}; refpix {r.meta.cal_step.refpix}',
          flush=True)
    return np.asarray(r.data, dtype=np.float32), ours, np.asarray(r.pixeldq), t, data_origin(r)


def main(step):
    logging.disable(logging.WARNING)
    P, O, T = [], [], []
    for f in FILES:
        p, o, dq, t, origin = levels(f, step)
        P.append(p), O.append(o), T.append(t)
    P, O, T = np.concatenate(P), np.concatenate(O), np.concatenate(T)
    D = P - O
    print(f'\nA. levels, pipeline minus ours ({len(P)} integrations, origin {origin})')
    print('   by group (median, and scatter over pixels of the time-median image):')
    for k in range(D.shape[1]):
        img = np.median(D[:, k], axis=0)
        print(f'     group {k}: median {np.median(img):+7.2f} DN, 16-84 % of pixels {np.percentile(img, 16):+7.2f} '
              f'to {np.percentile(img, 84):+7.2f}; odd minus even columns {np.median(img[:, 1::2]) - np.median(img[:, ::2]):+6.2f}'
              f'; rows 4-27 minus background rows {np.median(img[ROWS]) - np.median(img[BG]):+6.2f}')
    within = D - np.median(D, axis=2, keepdims=True)                # is it one number per column?
    print(f'   within a column (same integration, group): rms of the difference about its column median '
          f'{within.std():.3f} DN (0 if both remove one number per column)')
    col = np.median(D, axis=2)                                      # (n, ng, nc)
    print(f'   per integration, group and column: rms over time of the column value {col.std(0).mean():.2f} DN; '
          f'rms over columns {col.std(2).mean():.2f} DN; rms of the mean over columns in time {col.mean(2).std(0).mean():.2f} DN')
    # B. through the model
    m = ChargeResponse.load(REF)
    bad = (dq & 1) != 0
    res = {}
    for name, X in (('ours', O), ('pipeline', P)):
        st = m.prepare(np.median(X, axis=0).astype(float), bad=bad, origin=origin, limit=np.inf)
        res[name] = (st, X)
    use = ~(res['ours'][0].flagged | res['pipeline'][0].flagged) & ~bad[None]
    print(f'\nB. flagged group differences: ours {res["ours"][0].flagged[:, ROWS].sum()}, pipeline levels '
          f'{res["pipeline"][0].flagged[:, ROWS].sum()}, different {(res["ours"][0].flagged != res["pipeline"][0].flagged).sum()}'
          f'; valid group differences different: {(res["ours"][0].valid != res["pipeline"][0].valid).sum()}')
    L = {}
    for name, (st, X) in res.items():
        out = np.zeros((2, len(X), X.shape[-1]))
        for i in range(len(X)):
            Y = m.correct(X[i].astype(float), st)
            for j in range(2):                                      # 0: as corrected; 1: column 1/f removed after it
                if j:
                    Y = Y - np.median(Y[:, BG], axis=1, keepdims=True)
                out[j, i] = np.where(use, np.diff(Y, axis=0), 0)[:, ROWS].sum((0, 1))
        L[name] = out
        print(f'   {name}: corrected', flush=True)
    np.savez(OUT, t=T, **{f'light_{k}': v for k, v in L.items()}, dlevel=np.median(D, axis=0), use=use)
    o = np.argsort(T)
    T = T[o]
    cols = slice(16, 500)
    peak = np.median(O[:, -1], axis=0)[ROWS].max(0)
    for j, label in enumerate(('as corrected (the pipeline levels still carry each column\'s 1/f offset)',
                               'after removing each column\'s background-row median from the corrected reads '
                               '(the later 1/f step)')):
        Lo, Lp = L['ours'][j][o], L['pipeline'][j][o]
        w = Lo[:, cols].sum(1)
        w = w/np.median(w[:len(w)//6])
        depth = 1 - np.percentile(w, 5)
        tin, tout = w < 1 - 0.9*depth, w > 1 - 0.1*depth
        print(f'\n   {label}')
        print(f'   white light: depth ~{depth*1e6:.0f} ppm; {tin.sum()} integrations in transit, {tout.sum()} out')
        ratio = Lp/Lo - 1

        def dep(Lc):
            return 1 - Lc[tin].mean(0)/Lc[tout].mean(0)

        def err(r):                                                 # of a depth difference, from the ratio's scatter
            return r[tout].std(0)*np.sqrt(1/tin.sum() + 1/tout.sum())

        rw = Lp[:, cols].sum(1)/Lo[:, cols].sum(1) - 1
        wd = dep(Lp[:, cols].sum(1, keepdims=True))[0] - dep(Lo[:, cols].sum(1, keepdims=True))[0]
        print(f'   white light, pipeline levels / ours - 1: mean {rw.mean()*1e6:+.1f} ppm, rms in time {rw.std()*1e6:.1f} ppm'
              f' (white-light scatter out of transit, ours: {np.std(np.diff(w[tout]))/np.sqrt(2)*1e6:.0f} ppm)')
        print(f'   white-light depth, pipeline levels minus ours: {wd*1e6:+.2f} +- {err(rw)*1e6:.2f} ppm')
        print('   by 44-column bin: depth ours (ppm) | pipeline minus ours (ppm) | its error | rms in time of the '
              'light ratio (ppm) | scatter of ours (ppm) | peak level (kDN)')
        for c0 in range(16, 500, 44):
            sl = slice(c0, c0 + 44)
            lo, lp = Lo[:, sl].sum(1), Lp[:, sl].sum(1)
            r = lp/lo - 1
            a, b_ = dep(lo[:, None])[0], dep(lp[:, None])[0]
            sc = np.std(np.diff(lo[tout]/np.median(lo[tout])))/np.sqrt(2)
            print(f'     {c0:3d}-{c0 + 43:3d}: {a*1e6:7.0f} | {(b_ - a)*1e6:+8.2f} | {err(r)*1e6:6.2f} | {r.std()*1e6:8.1f} | '
                  f'{sc*1e6:7.0f} | {np.median(peak[sl])/1e3:5.1f}')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
