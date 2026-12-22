"""Correlated adjacent-read ramp fitting of JWST datamodels.

The array-level fitter is :func:`transitspectroscopy.core.ramps.fit_ramps`
(re-exported here). This module adds the JWST layer: reading gain and read noise
from CRDS reference files, writing rate datamodels, and a ``calwebb_detector1``
pipeline whose ramp-fitting step uses the correlated fitter.
"""
from copy import deepcopy
import json
import os

import numpy as np

from .core.provenance import option_record
from .core.ramps import difference_weights, fit_ramps, validate_selection  # noqa: F401


def jump_step_options(options, use_tso_jump):
    """SPARTA options after a jump step.

    With the TSO jump step, its JUMP_DET flags alone define the excluded differences: SPARTA's
    own rejection is off (``sigma=None``) unless ``sigma`` is given in ``options``.
    """
    options = dict(options or {})
    if use_tso_jump:
        options.setdefault('sigma', None)
    return options


def _check_timing(model, name):
    read_times = getattr(model.meta.exposure, 'read_times', None)
    if read_times is not None and len(read_times):
        raise ValueError(f'{name} requires uniform group timing; use JWST for read_times')
    if model.meta.exposure.nframes != 1:
        raise ValueError(f'{name} covariance requires NFRAMES=1')


def _resolve_references(model, options, reference_step=None):
    """Set ``gain`` and ``read_noise`` in ``options`` (in place), from CRDS or the override files where not given.

    Returns ({reference type: file}, gain factor)."""
    from stdatamodels.jwst import datamodels
    from jwst.ramp_fitting import RampFitStep
    from jwst.lib import reffile_utils
    overrides = {k: options.pop(k) for k in ('override_gain', 'override_readnoise') if k in options}
    step = reference_step if reference_step is not None else RampFitStep(**overrides)
    references = {}
    gain_factor = model.meta.exposure.gain_factor
    for kind, key, cls in (('gain', 'gain', datamodels.GainModel),
                           ('readnoise', 'read_noise', datamodels.ReadnoiseModel)):
        if key in options:
            if 'override_'+kind in overrides:
                raise ValueError(f'Supply either {key} or override_{kind}, not both')
            continue
        filename = overrides.get('override_'+kind) or step.get_reference_file(model, kind)
        if not filename or filename == 'N/A':
            raise ValueError(f'No {kind} reference available; supply an explicit {key}')
        filename = os.fspath(filename)
        references[kind] = filename
        with cls(filename) as ref:
            if reffile_utils.ref_matches_sci(model, ref):
                array = ref.data.copy()
            else:
                with reffile_utils.get_subarray_model(model, ref) as sub:
                    array = sub.data.copy()
            if kind == 'gain' and ref.meta.exposure.gain_factor is not None:
                gain_factor = ref.meta.exposure.gain_factor
        options[key] = array if kind == 'gain' else array*np.asarray(options['gain'])/np.sqrt(2.)
    return references, gain_factor


def _products(model, result, provenance, references, gain_factor):
    """(ImageModel, CubeModel) of the rates per integration ``result`` (data, err, var_poisson, var_rnoise, dq)"""
    from stdatamodels.jwst import datamodels
    cube = datamodels.CubeModel()
    cube.update(model)
    for key in ('data', 'err', 'var_poisson', 'var_rnoise', 'dq'):
        setattr(cube, key, result[key])
    if model.int_times is not None:
        cube.int_times = model.int_times.copy()
    stripe = getattr(model, 'int_times_stripe', None)
    if stripe is not None and len(stripe):
        cube.int_times_stripe = stripe.copy()
    image = datamodels.ImageModel()
    image.update(model)
    variance = result['err']**2
    valid = np.isfinite(variance) & (variance > 0) & ((result['dq'] & 1) == 0)
    precision = np.divide(1., variance, out=np.zeros_like(variance), where=valid)
    total = precision.sum(axis=0)
    weight = np.divide(precision, total, out=np.zeros_like(precision), where=total > 0)
    image.data = np.where(total > 0, np.sum(weight*np.where(valid, result['data'], 0.), axis=0), np.nan)
    for key in ('var_poisson', 'var_rnoise'):
        setattr(image, key, np.where(total > 0, np.sum(weight**2*np.where(valid, result[key], 0.), axis=0), np.nan))
    image.err = np.sqrt(image.var_poisson + image.var_rnoise)
    image.dq = np.bitwise_or.reduce(result['dq'] & np.uint32(0xfffffffe), axis=0)
    image.dq |= np.where(total > 0, 0, 1).astype(np.uint32)
    for product in (image, cube):
        product.meta.cal_step.ramp_fit = 'COMPLETE'
        product.meta.bunit_data = product.meta.bunit_err = 'DN/s'
        product.meta.exposure.gain_factor = gain_factor
        for kind, filename in references.items():
            getattr(product.meta.ref_file, kind).name = filename
        product.add_history_entry('transitspectroscopy ramp fit: '+json.dumps(provenance, sort_keys=True))
    return image, cube


def fit_model(model, *, reference_step=None, **options):
    """Return (ImageModel, CubeModel, diagnostics), resolving JWST references.

    Missing gain/read noise are read from CRDS (or override_gain/readnoise).
    JWST READNOISE is converted to per-read electrons as gain*reference/sqrt(2),
    matching stcal for NFRAMES=1. Explicit read_noise already has those units.
    """
    validate_selection('sparta', options)
    _check_timing(model, 'SPARTA')
    original_options = deepcopy(options)
    references, gain_factor = _resolve_references(model, options, reference_step)
    result = fit_ramps(model.data, group_time=model.meta.exposure.group_time,
                       nframes=model.meta.exposure.nframes, groupdq=model.groupdq,
                       pixeldq=model.pixeldq, **options)
    provenance = dict(method='sparta', implementation=1, paper='arXiv:2305.06240v1',
                      options=option_record(original_options), references=references)
    image, cube = _products(model, result, provenance, references, gain_factor)
    diagnostics = {k: result[k] for k in ('n_used', 'n_rejected', 'converged', 'residual_template')}
    diagnostics['provenance'] = provenance
    return image, cube, diagnostics


def fit_read_weights(model, state, *, charge_response=None, spill_rows=2, spill_cols=1, **options):
    """Return (ImageModel, CubeModel, diagnostics) of the rates from the zero group and the group differences with
    weights calibrated on transits (`transitspectroscopy.core.read_weights`).

    model : RampModel after the charge-response step (`jwst_references.charge_response_step`).
    state : the `ExposureState` of that step. charge_response : the `ChargeResponse` used.
    spill_rows, spill_cols : the neighbours of a flagged pixel, as given to the step.

    Options
    -------
    errors : `ReadErrors` or path of its reference file.
    depth, leverage : the target's transit depth, and sum over the exposure's integrations of (transit shape -
        its mean)^2 (shape 0 out of transit, 1 at its deepest).
    zero_ratio : charge of the zero group over a group difference's (default: measured on the median ramp).
    reset_window : integrations of the running mean of the rows' reset level (default 220; 0: not corrected).
    gain, read_noise, override_gain, override_readnoise : as in `fit_model`, for the variances only.
    """
    from stdatamodels.jwst.datamodels import dqflags
    from .core.read_weights import ReadErrors, prepare_read_weights, reset_level, smooth_level, weighted_rates
    validate_selection('read_weights', options)
    if charge_response is None or state is None or state.median_ramp is None:
        raise ValueError("ramp_fit_method='read_weights' needs the charge-response step of the same run, with its "
                         'state fixed for the exposure (charge_response in detector_calibration, not per_segment)')
    if charge_response.profile_axis != 'rows':
        raise ValueError('the read weights are only implemented for traces whose profile runs along the rows')
    _check_timing(model, 'read_weights')
    provenance_options = {k: v for k, v in options.items() if not isinstance(v, ReadErrors)}
    errors, depth, leverage = (options.pop(k) for k in ('errors', 'depth', 'leverage'))
    zero_ratio, window = options.pop('zero_ratio', None), options.pop('reset_window', 220)
    if not isinstance(errors, ReadErrors):
        errors = ReadErrors.load(errors)
    references, gain_factor = _resolve_references(model, options)
    gain, read_noise = np.asarray(options['gain'], dtype=float), np.asarray(options['read_noise'], dtype=float)

    dnu, sat, jump = (dqflags.pixel[n] for n in ('DO_NOT_USE', 'SATURATED', 'JUMP_DET'))
    pixeldq = np.asarray(model.pixeldq)
    bad = (pixeldq & dnu) != 0
    reads = state.flagged_reads()
    flagged = reads | charge_response.spill_guard(reads, spill_rows, spill_cols)
    levels = state.median_ramp
    weights = prepare_read_weights(levels, charge_response.correct(levels, state), flagged, reads.any(0), errors,
                                   depth, leverage, bad=bad, zero_ratio=zero_ratio, spill_rows=spill_rows,
                                   spill_cols=spill_cols)
    data, gdq = np.asarray(model.data), np.asarray(model.groupdq)
    good = (gdq & (dnu | sat)) == 0
    valid = good.copy()
    valid[:, 1:] &= good[:, :-1] & ((gdq[:, 1:] & jump) == 0)
    drift = None
    if window:
        usable = np.where((gdq & (dnu | sat | jump)) == 0, data, np.nan) if weights.faint.any() else data
        level = reset_level(usable, weights.faint)
        drift = smooth_level(level - np.where(weights.faint.any(1), weights.reset, 0), window)
        del usable
    known = np.isfinite(gain) & (gain > 0) & np.isfinite(read_noise)
    fit = weighted_rates(data, weights, valid, drift, gain=np.where(known, gain, np.nan),
                         read_noise=np.where(known, read_noise/np.where(known, gain, 1), np.nan),
                         reset_noise=errors.reset_noise)
    group_time = model.meta.exposure.group_time
    usable = np.isfinite(fit['rate']) & ~bad & known
    dq = np.broadcast_to(pixeldq, usable.shape).astype(np.uint32)
    dq |= np.where((gdq & jump).any(1), np.uint32(jump), np.uint32(0))
    dq |= np.where((gdq & sat).any(1), np.uint32(sat), np.uint32(0))
    dq = np.where(usable, dq, dq | np.uint32(dnu))
    result = dict(data=np.where(usable, fit['rate']/group_time, np.nan).astype(np.float32), dq=dq)
    for key in ('var_poisson', 'var_rnoise'):
        result[key] = np.where(usable, fit[key]/group_time**2, np.nan).astype(np.float32)
    result['err'] = np.sqrt(result['var_poisson'] + result['var_rnoise'])
    provenance = dict(method='read_weights', implementation=1, options=option_record(provenance_options),
                      errors=errors.metadata, references=references, zero_ratio=weights.ratio)
    image, cube = _products(model, result, provenance, references, gain_factor)
    diagnostics = dict(weights=weights.weights.astype(np.float32), expected=weights.expected.astype(np.float32),
                       guarded=weights.guarded, faint=weights.faint,
                       drift=np.zeros((len(data), data.shape[2])) if drift is None else drift,
                       replaced=fit['replaced'].astype(np.float32), provenance=provenance)
    return image, cube, diagnostics


def detector1_class(options=None):
    """Official Detector1 with only its ramp-fitting step replaced.

    This keeps MIRI reset/firstframe/lastframe corrections and gain_scale in
    their official order. Options belong to this invocation, never global state.
    """
    from jwst.pipeline import Detector1Pipeline
    from jwst.ramp_fitting import RampFitStep
    configured = deepcopy(options or {})
    validate_selection('sparta', configured)

    class CorrelatedRampFitStep(RampFitStep):
        # Explicit arrays/files need no additional CRDS reference prefetch.
        reference_file_types = [kind for kind, key in (('gain', 'gain'), ('readnoise', 'read_noise'))
                                if key not in configured and 'override_'+kind not in configured]

        def process(self, step_input):
            from stdatamodels.jwst import datamodels
            with datamodels.open(step_input) as model:
                local = deepcopy(configured)
                for key in ('firstgroup', 'lastgroup'):
                    value = getattr(self, key)
                    if value is not None:
                        local.setdefault(key, value)
                image, cube, self.ramp_diagnostics = fit_model(model, reference_step=self, **local)
            return image, cube

    class CorrelatedDetector1Pipeline(Detector1Pipeline):
        step_defs = dict(Detector1Pipeline.step_defs, ramp_fit=CorrelatedRampFitStep)

    return CorrelatedDetector1Pipeline
