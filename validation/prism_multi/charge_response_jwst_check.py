"""The JWST layer of the charge-response step on real data: a visit's segments as RampModels (blocks of the full
32-row SUB512 window, recorded levels = raw - superbias - background rows, the subarray's true origin), through
prepare_charge_response (median ramp over the segments, flags from the model) and charge_response_step. Compared with
version 4's research code on rows 4-27 (the per-pixel group differences as charge and their column sums).
  python prism_multi/charge_response_jwst_check.py <visit>     (from validation/, PYTHONPATH=prism_multi)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tests'))
import _support  # noqa: E402,F401
import flag_pipeline_fit as P  # noqa: E402
import flag_pipeline_pixel as PX  # noqa: E402
import flow_law as FL  # noqa: E402
import spill_flag_test as SF  # noqa: E402
import spill_law2 as S2  # noqa: E402
import transit_test_bestmodel as TB  # noqa: E402
from stdatamodels.jwst import datamodels as dm  # noqa: E402
from transitspectroscopy.core.charge_response import ChargeResponse  # noqa: E402
from transitspectroscopy.jwst_references import charge_response_step, prepare_charge_response  # noqa: E402

REF = Path('runs/prism_multi/ref/prism_nrs1_sub512_charge_response.fits')


def main(v):
    files = SF.block_files(v)
    ze = np.load(P.OUT/v/'extract.npz')
    bad24 = ze['bad']
    ramps = []
    for f in files:
        z = np.load(f, allow_pickle=True)
        h = json.loads(str(z['header']))
        X = (z['blk'] - z['bgblk'][:, :, None]).astype(np.float32)
        r = dm.RampModel(data=X, groupdq=np.zeros(X.shape, np.uint8), pixeldq=np.zeros(X.shape[2:], np.uint32))
        r.meta.subarray.xstart, r.meta.subarray.ystart = int(h['SUBSTRT1']), int(h['SUBSTRT2'])
        r.pixeldq[FL.RW[0]:FL.RW[-1] + 1][bad24] |= 1                 # the research bad pixels: DO_NOT_USE
        ramps.append(r)
    m = ChargeResponse.load(REF)
    own = '--own-median' in sys.argv
    Xmed = ze['Xmed'].astype(float)
    if own:
        m, st = prepare_charge_response(ramps, m)
    else:                                                          # the research median ramp, rows 4-27 (code check)
        med = np.median(ramps[0].data, axis=0).astype(float)
        med[:, FL.RW[0]:FL.RW[-1] + 1] = Xmed
        m, st = prepare_charge_response(ramps, m, median_ramp=med)
    print('median ramp:', 'the step\'s own (median of the segments\' medians)' if own else 'the research one')
    nb = sum(r.data.shape[0] for r in ramps)
    print(f'{v}: {len(ramps)} segments, {nb} blocks; state: {st.flagged[:, FL.RW[0]:FL.RW[-1] + 1].any(0).sum()} '
          f'pixels flagged (full or past the limit) in rows 4-27')
    # research: median ramp and validity of rows 4-27
    okm = S2.valid_groups(Xmed)
    rows = slice(FL.RW[0], FL.RW[-1] + 1)
    print(f'  valid group differences, rows 4-27: {np.mean(st.valid == okm)*100:.3f} % equal to the research '
          'median ramp\'s (the step takes the median over all integrations of the segments)')
    fpa, fcap = PX.fpix('0.003')
    raw = [r.data.copy() for r in ramps]
    out = [charge_response_step(r, m, st, spill_rows=0, spill_cols=0, exposure_flags=False) for r in ramps]
    dmax, csr, msr = 0, [], []
    for Xs, o in zip(raw, out):
        for i in range(0, len(Xs), max(1, len(Xs)//3)):
            Xb = TB.fix(Xs[i, :, rows].astype(float), bad24[None])
            Y = PX.resp_pix(Xb[None].astype(np.float32), fpa, fcap)[0].astype(float)
            Gr = np.diff(Y, axis=0) - S2.redistribution(Xb, okm)
            Gm = np.diff(o.data[i, :, rows].astype(float), axis=0)
            good = ~bad24[None] & ~np.roll(bad24, 1, 1)[None] & ~np.roll(bad24, -1, 1)[None]
            d = np.where(good, Gm - Gr, 0)[:, 2:-2, 2:-2]
            if np.abs(d).max() > dmax:
                k, rr_, cc_ = np.unravel_index(np.abs(d).argmax(), d.shape)
                where = (int(k), int(rr_) + 2 + FL.RW[0], int(cc_) + 2, float(Gr[k, rr_ + 2, cc_ + 2]))
            dmax = max(dmax, np.abs(d).max())
            cr, cm_ = np.where(good, Gr, 0).sum(1), np.where(good, Gm, 0).sum(1)
            csr.append(np.abs(cm_ - cr)[:, 16:500]/np.maximum(np.abs(cr[:, 16:500]), 1e3))
            Mr = S2.redistribution(Xb, okm)
            Mm = np.diff(Y, axis=0) - Gm                               # ours: our corrected minus research curve
            lin = np.where(good, np.diff(Y, axis=0), 0).sum(1)
            msr.append((np.abs((np.diff(m.linearize(Xs[i].astype(float), (958, 1024)), axis=0)[:, rows] - Gm).sum(1)
                               - Mr.sum(1))/np.maximum(np.abs(lin), 1e3))[:, 16:500])
    csr = np.concatenate(csr)
    msr = np.concatenate(msr)
    print(f'  corrected group differences vs research (good pixels, interior): max |diff| {dmax:.3g} DN; column sums: '
          f'median {np.median(csr)*1e6:.2f} ppm, max {csr.max()*1e6:.1f} ppm; worst pixel (difference, SUB512 row, column, research value) {where}; '
          f'columns above 10 ppm: {sorted(set(np.where(csr > 1e-5)[1] + 16))[:20]}')
    print(f'  charge moved, column sums over all rows 4-27 (bad pixels included) vs research: median '
          f'{np.median(msr)*1e6:.2f} ppm, max {msr.max()*1e6:.1f} ppm of the column\'s light')


if __name__ == '__main__':
    main(sys.argv[1])
