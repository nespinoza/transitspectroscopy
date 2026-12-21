"""Write the PRISM (NRS1, SUB512) charge-response reference file of transitspectroscopy.core.charge_response from the
trained research products: version 4's model.

- shared curve and flow law: retrain_recorded.npz '50000|M2 clip|train' (M2 on recorded levels: 4-power curve,
  row-edge wells with the trace profile, coupling +-1 row / +-1 column / +-2 rows, fill onset along rows and columns,
  directional drift +1 row / +1 column), ceiling 50 kDN, reach 6 rows x 1 column;
- each pixel's own term f_p: pixel_level_shape_rec.npz, prior 0.003 (knots 0, 20, 30, 36, 42 kDN; held above the
  level its training light reached), on subarray rows 4-27 (full-frame rows 962-985, columns 1024-1535, 0-based);
- flow window: the same rows 4-27 x 512 columns, where the law was trained (rows 0-3 and 28-31 hold the background
  rows and, in some columns, a bright row 0 that is not light from the trace).
Index map of the research parameter vector (joint_shared_law / joint_reach / fill_onset / direction_test layout):
  0-5 curve u^1..u^6 | 6-8 row-edge wells m1-3 | 18-19 coupling rows m1-2 | 20-21 coupling columns m1-2 |
  34-35 coupling +-2 rows m1-2 | 38-40 onset rows m1-3 | 41-43 onset columns m1-3 | 44-48 drift rows u1-3, g1-2 |
  49-53 drift columns u1-3, g1-2. Every other entry is 0 in M2 (checked here).
  python prism_multi/make_charge_response_ref.py      (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/ref/prism_nrs1_sub512_charge_response.fits
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tests'))
import _support  # noqa: E402,F401  (this checkout as transitspectroscopy)
import flow_law as FL  # noqa: E402
from transitspectroscopy.core.charge_response import ChargeResponse  # noqa: E402

OUT = Path('runs/prism_multi/ref')
FPIX = Path('runs/prism_multi/diff/pixel_level_shape_rec.npz')
PRIOR = '0.003'
KNOTS = (0.0, 20e3, 30e3, 36e3, 42e3)
SUB_ORIGIN = (958, 1024)                                                    # SUB512 (SUBSTRT2 959, SUBSTRT1 1025)
ROWS = (4, 28)

INDEX = {6: 'edge_rows_m1', 7: 'edge_rows_m2', 8: 'edge_rows_m3',
         18: 'couple_rows_m1', 19: 'couple_rows_m2', 20: 'couple_cols_m1', 21: 'couple_cols_m2',
         34: 'couple_rows2_m1', 35: 'couple_rows2_m2',
         38: 'onset_rows_m1', 39: 'onset_rows_m2', 40: 'onset_rows_m3',
         41: 'onset_cols_m1', 42: 'onset_cols_m2', 43: 'onset_cols_m3',
         44: 'drift_rows_u1', 45: 'drift_rows_u2', 46: 'drift_rows_u3', 47: 'drift_rows_g1', 48: 'drift_rows_g2',
         49: 'drift_cols_u1', 50: 'drift_cols_u2', 51: 'drift_cols_u3', 52: 'drift_cols_g1', 53: 'drift_cols_g2'}


def build():
    assert FL.LEVELS == 'recorded'
    th = FL.m2_theta()
    left = [i for i in np.where(th != 0)[0] if i >= 6 and i not in INDEX]
    assert not left, f'M2 terms without a generic name: {left}'
    z = np.load(FPIX)
    nr = ROWS[1] - ROWS[0]
    a = z[f'a|{PRIOR}'].reshape(nr, 512, len(KNOTS))
    lmax = z[f'lmax|{PRIOR}'].reshape(nr, 512)
    return ChargeResponse(
        curve=tuple(float(c) for c in th[:6]),
        flows={n: float(th[i]) for i, n in INDEX.items()},
        pixel_knots=KNOTS, pixel_coeffs=a, pixel_cap=np.where(lmax > 0, lmax, np.inf),
        pixel_origin=(SUB_ORIGIN[0] + ROWS[0], SUB_ORIGIN[1]),
        flow_window=(SUB_ORIGIN[0] + ROWS[0], SUB_ORIGIN[0] + ROWS[1], SUB_ORIGIN[1], SUB_ORIGIN[1] + 512),
        scale=6e4, ceiling=5e4, onset=36e3, onset_width=14e3, reach=6, reach_cols=1, full_fraction=0.5,
        full_level=25e3, profile_axis='rows', read_noise=7.0,
        metadata=dict(instrument='NIRSPEC', detector='NRS1', mode='PRISM', subarray='SUB512',
                      levels='recorded: raw - superbias - column median of the background rows (0-4, 27-31)',
                      curve_and_flows="retrain_recorded.npz '50000|M2 clip|train'",
                      pixel_terms=f'pixel_level_shape_rec.npz prior {PRIOR}',
                      training='archive PRISM TSOs; WASP-39 and SOSS held out', version='4'))


if __name__ == '__main__':
    m = build()
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT/'prism_nrs1_sub512_charge_response.fits'
    m.save(f)
    m2 = ChargeResponse.load(f)
    assert m2.flows == m.flows and np.allclose(m2.curve, m.curve)
    assert np.allclose(m2.pixel_coeffs, m.pixel_coeffs.astype(np.float32))
    print(f'{f}: {sum(v != 0 for v in m.flows.values())} flow terms, curve {np.round(m.curve, 4)}, '
          f'{(np.abs(m.pixel_coeffs).sum(-1) > 0).sum()} pixels with their own term; {f.stat().st_size/1e3:.0f} kB')
