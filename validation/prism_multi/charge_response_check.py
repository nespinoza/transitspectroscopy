"""Does the generic charge-response module reproduce version 4's research code?

For a visit: the median ramp sets the valid group differences (S2.valid_groups); on a few blocks of recorded levels the
research code gives each group difference as charge, diff(PX.resp_pix(X)) - S2.redistribution(X, ok), and the module
gives diff(ChargeResponse.correct(X, state)) from the reference file. Compared in DN, all pixels and away from the
array edges (the research code wraps its shifts around the 24 x 512 window, the module does not); and the column sums.
Two profile options: refitted per block (as the research code) and fixed per exposure from the median ramp (the step's
default: one fit per exposure instead of one per integration).
  python prism_multi/charge_response_check.py <visit> [nblocks]     (from validation/, PYTHONPATH=prism_multi)
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tests'))
import _support  # noqa: E402,F401
import flag_pipeline_fit as P  # noqa: E402
import flag_pipeline_pixel as PX  # noqa: E402
import spill_law2 as S2  # noqa: E402
import zero_group_model as ZG  # noqa: E402
from transitspectroscopy.core.charge_response import ChargeResponse  # noqa: E402

REF = Path('runs/prism_multi/ref/prism_nrs1_sub512_charge_response.fits')


def main(v, nb=6):
    m = ChargeResponse.load(REF)
    z = np.load(P.OUT/v/'extract.npz')
    Xmed = z['Xmed'].astype(float)
    okm = S2.valid_groups(Xmed)
    fpa, fcap = PX.fpix('0.003')
    X = ZG.xblocks(v)
    idx = np.linspace(0, len(X) - 1, nb).astype(int)
    origin = m.pixel_origin                                          # the blocks are rows 4-27 of SUB512
    t0 = time.time()
    st = m.prepare(Xmed, origin=origin)
    t1 = time.time()
    print(f'{v}: valid group differences module vs research: {np.mean(st.valid == okm)*100:.4f} % equal '
          f'(interior {np.mean((st.valid == okm)[:, 6:-6, 1:-1])*100:.4f} %); prepare {t1 - t0:.1f} s')
    inner = (slice(None), slice(None), slice(2, -2), slice(2, -2))
    for refit in (True, False):
        dmax, dint, col, colrel, tt, rel = 0, 0, [], [], 0, []
        for i in idx:
            Xb = np.asarray(X[i], dtype=float)
            Y = PX.resp_pix(Xb[None].astype(np.float32), fpa, fcap)[0].astype(float)
            Gr = np.diff(Y, axis=0) - S2.redistribution(Xb, okm)
            t = time.time()
            Gm = np.diff(m.correct(Xb, st, refit_profile=refit), axis=0)
            tt += time.time() - t
            d = (Gm - Gr)[None]
            dmax = max(dmax, np.abs(d).max())
            dint = max(dint, np.abs(d[inner]).max())
            cs_r, cs_m = Gr.sum(1), Gm.sum(1)
            col.append(np.abs(cs_m - cs_r).max())
            lit = Gr > 1e3
            rel.append((np.abs(Gm - Gr)/np.maximum(Gr, 1))[lit])
            colrel.append(np.nanmax(np.abs(cs_m - cs_r)/np.maximum(np.abs(cs_r), 1e3)))
        print(f'  profile {"refitted per block" if refit else "fixed per exposure"}: max |diff| all pixels '
              f'{dmax:.3g} DN, interior {dint:.3g} DN; column sums max {max(col):.3g} DN '
              f'({max(colrel)*1e6:.2f} ppm of the column); pixels above 1 kDN per group: |diff|/light median '
              f'{np.median(np.concatenate(rel))*1e6:.0f} ppm, 99.9 % {np.percentile(np.concatenate(rel), 99.9)*1e6:.0f} ppm; '
              f'{tt/len(idx):.2f} s per block')


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6)
