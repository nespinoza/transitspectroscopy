"""PYTHONPATH=prism_multi python prism_multi/offset_pixels_check.py: the pixels `jwst_references.offset_pixels` finds in the
two exposures run end to end, without the CRDS bad-pixel mask (from the exposure states wasp39_prism_chresp.sh and trappist1_chresp.sh save)"""
import sys

import numpy as np
from stdatamodels.jwst.datamodels import RampModel

sys.path.insert(0, '../tests')
import _support  # noqa: E402,F401
from transitspectroscopy.core.charge_response import ChargeResponse  # noqa: E402
from transitspectroscopy.jwst_references import combine_exposure_summaries, prepare_charge_response  # noqa: E402

REF = 'runs/prism_multi/ref/prism_nrs1_sub512_charge_response.fits'
for name, path in (('WASP-39 b', 'runs/wasp39/prism_chresp'), ('TRAPPIST-1 h', 'runs/prism_multi/trappist1_chresp')):
    summary = combine_exposure_summaries([path + '/state_exposure.npz'])
    ng, nr, nc = summary['median_ramp'].shape
    ramp = RampModel((1, ng, nr, nc))
    ramp.meta.subarray.xstart, ramp.meta.subarray.ystart = 1025, 959          # SUB512 on NRS1
    ramp.meta.subarray.xsize, ramp.meta.subarray.ysize = nc, nr
    model, state = prepare_charge_response([ramp], ChargeResponse.load(REF), summary=summary)
    print(name, 'origin', state.origin, 'pixels (row, column):',
          [tuple(map(int, p)) for p in zip(*np.where(state.offset))])
