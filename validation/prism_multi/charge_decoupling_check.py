"""The pipeline step (transitspectroscopy.charge_decoupling.ChargeDecouplingStep) run as the JWST pipeline runs its own,
against the package's detector_calibration, on 200 real integrations with the exposure's state: same ramps and flags?
  python prism_multi/charge_decoupling_check.py <uncal> <folder with state_exposure.npz> <response.fits> <limit.fits>"""
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tests'))
import _support  # noqa: E402,F401
import transitspectroscopy as ts  # noqa: E402
from jwst.dq_init import DQInitStep  # noqa: E402
from jwst.refpix import RefPixStep  # noqa: E402
from jwst.saturation import SaturationStep  # noqa: E402
from jwst.superbias import SuperBiasStep  # noqa: E402
from stdatamodels.jwst import datamodels  # noqa: E402
from transitspectroscopy.charge_decoupling import ChargeDecouplingStep  # noqa: E402
from transitspectroscopy.jwst_references import charge_response_step, prepare_charge_response  # noqa: E402

uncal, out, response, limit = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
work = out/'work_step'
work.mkdir(exist_ok=True)
with datamodels.Level1bModel(uncal) as model:
    chunk = datamodels.Level1bModel(data=np.asarray(model.data[:200]))
    chunk.update(model, only=None)
    chunk.meta.exposure.integration_end = 200
    chunk.save(str(work/'chunk_uncal.fits'))
r = DQInitStep.call(str(work/'chunk_uncal.fits'))
r = SaturationStep.call(r, n_pix_grow_sat=0, override_saturation=limit)
r = SuperBiasStep.call(r)
r = RefPixStep.call(r)
state = str(out/'state_exposure.npz')
new = ChargeDecouplingStep.call(r, response_file=response, user_state=state, save_coverage=True, output_dir=str(work))
m, st = prepare_charge_response([r], response, summary=state)
old = charge_response_step(r.copy(), m, st)
print('step against function: largest difference', float(np.nanmax(abs(new.data - old.data))), 'DN; flags equal',
      bool(np.array_equal(new.groupdq, old.groupdq)), '; linearity', new.meta.cal_step.linearity)
c = np.load(next(work.glob('*coverage.npz')))
lit = c['level'] > 5e3
print('pixels above 5 kDN: trained, above training, no term =', [int(((c['code'] == k) & lit).sum()) for k in range(3)])
shutil.copy(next(work.glob('*coverage.npz')), out/'coverage.npz')
