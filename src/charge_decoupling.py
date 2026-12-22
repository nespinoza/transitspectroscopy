"""`ChargeDecouplingStep`: the charge-response correction as a step of the JWST pipeline.

It takes the place of the linearity step of calwebb_detector1: each read goes back to charge with its pixel's own
curve, and the charge that moved between neighbouring pixels is given back to the pixel its light fell on
(`transitspectroscopy.core.charge_response`). It runs where linearity runs (after superbias and refpix), on ramps whose
saturation step used the calibration-limit file (`transitspectroscopy.jwst_references.write_calibration_limit`) with
``n_pix_grow_sat = 0``::

    from transitspectroscopy.charge_decoupling import ChargeDecouplingStep
    result = ChargeDecouplingStep.call(ramp, response_file='prism_nrs1_sub512_charge_response.fits')

What must not change within an exposure (which group differences are usable, the trace profile, the flagged reads)
comes from a median ramp. An exposure in several segments needs one for all of them: run the step on each segment with
``save_state=True`` and ``stop_after_state=True``, join the files with
`transitspectroscopy.jwst_references.combine_exposure_summaries`, then run it with ``user_state`` set to the result.

There is no CRDS reference type for the coefficients yet, so ``response_file`` names the file; without it the step is
skipped. The header keyword is that of the linearity step (S_LINEAR), which this step replaces.
"""
import logging
from pathlib import Path

import numpy as np
from jwst.stpipe import Step
from stdatamodels.jwst import datamodels
from stpipe import config_parser

from .core.charge_response import ChargeResponse
from .jwst_references import (charge_response_step, combine_exposure_summaries, exposure_coverage, exposure_summary,
                              prepare_charge_response)

__all__ = ['ChargeDecouplingStep']

log = logging.getLogger(__name__)


class ChargeDecouplingStep(Step):
    """Take reads back to charge and undo the charge exchanged between pixels, in place of the linearity step."""

    class_alias = 'charge_decoupling'

    spec = """
        response_file = string(default=None)  # Charge-response reference file (FITS)
        user_state = string(default=None)  # Summary of the whole exposure (npz); default: from the input alone
        save_state = boolean(default=False)  # Save the summary of the input (npz)
        stop_after_state = boolean(default=False)  # Only make the summary; return the input uncorrected
        refit_profile = boolean(default=False)  # Fit the trace profile in every integration
        spill_rows = integer(min=0, default=2)  # Rows around a pixel past its limit to exclude
        spill_cols = integer(min=0, default=1)  # Columns around a pixel past its limit to exclude
        exposure_flags = boolean(default=True)  # Same SATURATED flags in every integration
        save_coverage = boolean(default=False)  # Save maps of the pixels' trained levels (npz)
    """  # noqa: E501

    reference_file_types = []

    @classmethod
    def get_config_from_reference(cls, dataset, disable=None, **kwargs):
        """No parameters from CRDS: it has none for this step, and asking logs an error"""
        return config_parser.ConfigObj()

    def process(self, step_input):
        """Correct a RampModel (or file); returns a RampModel"""
        result = self.prepare_output(step_input, open_as_type=datamodels.RampModel)
        if self.response_file is None:
            log.warning('No response_file given. The charge decoupling step will be skipped')
            result.meta.cal_step.linearity = 'SKIPPED'
            return result
        model = ChargeResponse.load(self.response_file)
        self._check_mode(result, model)
        if self.user_state is not None:
            summary = combine_exposure_summaries([self.user_state])
        else:
            summary = exposure_summary([result], self._path(result, 'state') if self.save_state else None)
        if self.stop_after_state:
            return result
        if self.user_state is None and ((result.meta.exposure.segment_number or 1) > 1 or not self._whole(result)):
            log.warning('This is one segment of a longer exposure and no user_state was given: what should be fixed '
                        'per exposure is fixed for this segment only, and the flux can step between segments')
        model, state = prepare_charge_response([result], model, summary=summary)
        cover = exposure_coverage(model, state)
        inside = cover['level'] > 5e3
        n = [int(((cover['code'] == k) & inside).sum()) for k in range(3)]
        log.info('Pixels above 5 kDN: %d with their own term trained up to their level, %d above it (term held at its '
                 'last value), %d with the shared curve alone. None is flagged for this.', *n)
        if self.save_coverage:
            np.savez(self._path(result, 'coverage'), **cover)
        result = charge_response_step(result, model, state, refit_profile=self.refit_profile,
                                      spill_rows=self.spill_rows, spill_cols=self.spill_cols,
                                      exposure_flags=self.exposure_flags)
        return result

    @staticmethod
    def _whole(ramp):
        total = ramp.meta.exposure.nints
        return total is None or ramp.data.shape[0] >= total

    @staticmethod
    def _check_mode(ramp, model):
        """warn when the coefficients belong to another detector or mode"""
        have = dict(detector=ramp.meta.instrument.detector, subarray=ramp.meta.subarray.name,
                    mode=ramp.meta.instrument.grating or ramp.meta.instrument.filter)
        for key, value in have.items():
            want = model.metadata.get(key)
            if want and value and str(want).upper() != str(value).upper():
                log.warning('The response file was trained for %s = %s; this exposure has %s', key, want, value)

    def _path(self, ramp, what):
        name = Path(ramp.meta.filename or 'exposure').stem
        folder = Path(self.output_dir or '.')
        return str(folder/f'{name}_chargedecoupling_{what}.npz')
