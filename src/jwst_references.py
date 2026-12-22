"""JWST adapter of the charge-response correction and the calibration limit (`transitspectroscopy.core`).

Two pieces replace two steps of calwebb_detector1:

- saturation: the JWST step with a calibration-limit reference file (`write_calibration_limit`, in the layout of the
  CRDS saturation reference) and ``n_pix_grow_sat = 0``: only the pixel at its limit is flagged, not its neighbours;
- linearity: `charge_response_step`, which takes each read back to charge with the pixel's own curve and removes the
  charge the model says moved between pixels (`transitspectroscopy.core.charge_response.ChargeResponse`).

What is fixed once per exposure (valid group differences for the flows, the trace profile, which reads are past the
limit) comes from the median ramp of all its segments (`prepare_charge_response`), so it cannot switch from one
integration to the next.
"""
import logging

import numpy as np

from .core.charge_response import ChargeResponse
from .core.read_weights import zero_group_ratio

__all__ = ['write_calibration_limit', 'data_origin', 'exposure_median_ramp', 'exposure_summary',
           'combine_exposure_summaries', 'prepare_charge_response',
           'charge_response_step', 'exposure_coverage', 'CHARGE_RESPONSE_HISTORY']

log = logging.getLogger(__name__)

CHARGE_RESPONSE_HISTORY = 'transitspectroscopy: charge-response correction (linearity)'


def data_origin(model):
    """(row, column) of a model's first pixel on the full detector, 0-based"""
    return int(model.meta.subarray.ystart) - 1, int(model.meta.subarray.xstart) - 1


def write_calibration_limit(path, limit, origin, template, info=None, measured_clamps=None, overwrite=True):
    """Write a calibration-limit map as a saturation reference file (the layout of ``template``, a CRDS saturation
    reference: its subarray, DQ and extensions are kept).

    limit : (nr, nc) raw DN, the window starting at ``origin`` (row, column; full detector, 0-based).
    info : dict from `transitspectroscopy.core.calibration_limit.calibration_limit`; its ``default`` fills the
        template's pixels outside the window (else the template's values stay there). With ``factor`` (of
        `transitspectroscopy.core.calibration_limit.clamp_factor`), the header records it (CLAMPFAC) and the history
        says unmeasured pixels hold template / factor - margin. NaN in ``limit`` keeps the template's value.
    measured_clamps : (nr, nc), optional, written as the MEASURED_CLAMP extension.
    """
    from astropy.io import fits
    info = info or {}
    with fits.open(template) as hd:
        h0 = hd[0].header.copy()
        t_r0 = int(h0.get('SUBSTRT2', 1)) - 1
        t_c0 = int(h0.get('SUBSTRT1', 1)) - 1
        sci = hd['SCI'].data.astype(np.float32)
        if 'default' in info:
            sci = np.full_like(sci, info['default'])
        meas = np.full_like(sci, np.nan)
        r0, c0 = origin[0] - t_r0, origin[1] - t_c0
        nr, nc = np.shape(limit)
        rs, cs = max(0, -r0), max(0, -c0)
        re, ce = min(nr, sci.shape[0] - r0), min(nc, sci.shape[1] - c0)
        if not (rs < re and cs < ce):
            raise ValueError('the limit window does not overlap the template reference')
        lim = np.asarray(limit, dtype=float)[rs:re, cs:ce]
        win = sci[r0 + rs:r0 + re, c0 + cs:c0 + ce]
        sci[r0 + rs:r0 + re, c0 + cs:c0 + ce] = np.where(np.isfinite(lim), lim, win)
        if measured_clamps is not None:
            meas[r0 + rs:r0 + re, c0 + cs:c0 + ce] = np.asarray(measured_clamps)[rs:re, cs:ce]
        h0['DESCRIP'] = 'Calibration limit (raw DN): not physical saturation'
        h0['AUTHOR'] = 'transitspectroscopy'
        import textwrap
        tname = getattr(template, "name", template)
        if 'factor' in info:
            other = (f'else {tname} / {info["factor"]:.4f} minus the same margin; pixels without a saturation check '
                     'in the template keep its value')
            h0['CLAMPFAC'] = (round(float(info['factor']), 5), 'template = CLAMPFAC x measured clamp')
        else:
            other = f'else {info.get("default", float("nan")):.0f} DN'
        if 'margin' in info:
            h0['CLAMPMRG'] = (float(info['margin']), '[DN] limit = clamp - CLAMPMRG')
        text = ('Values: raw-DN signal above which a pixel cannot be calibrated (measured clamp minus '
                f'{info.get("margin", float("nan")):.0f} DN where measured, {other}). Not physical saturation. '
                f'Use with n_pix_grow_sat = 0. Template: {tname}.')
        for line in textwrap.wrap(text, 70):
            h0.add_history(line)
        hl = [fits.PrimaryHDU(header=h0), fits.ImageHDU(sci, header=hd['SCI'].header, name='SCI'), hd['DQ'].copy()]
        if measured_clamps is not None:
            hl.append(fits.ImageHDU(meas, name='MEASURED_CLAMP'))
        hl += [x.copy() for x in hd[1:] if x.name not in ('SCI', 'DQ', 'MEASURED_CLAMP')]
        fits.HDUList(hl).writeto(path, overwrite=overwrite)
    return path


def _weighted_median(meds, counts):
    """median over the first axis of ``meds`` (n, ...), each repeated ``counts`` times"""
    meds = np.stack(meds)
    if len(meds) == 1:
        return meds[0].astype(float)
    order = np.argsort(meds, axis=0)
    w = np.asarray(counts, dtype=float)[order]
    cw = np.cumsum(w, axis=0)
    pick = (cw >= 0.5*cw[-1]).argmax(axis=0)
    srt = np.take_along_axis(meds, order, axis=0)
    return np.take_along_axis(srt, pick[None], axis=0)[0].astype(float)


def exposure_median_ramp(ramps, max_integrations=2000):
    """(ng, nr, nc) median ramp of an exposure's segments (RampModels): the median over each segment's integrations
    (at most ``max_integrations`` of them, evenly spaced), then over segments weighted by their number of
    integrations (median of the segment medians, repeated by count)"""
    meds, counts = [], []
    for r in ramps:
        n = r.data.shape[0]
        idx = np.unique(np.linspace(0, n - 1, min(n, max_integrations)).astype(int))
        meds.append(np.nanmedian(np.asarray(r.data[idx], dtype=np.float32), axis=0))
        counts.append(n)
    return _weighted_median(meds, counts)


def exposure_summary(ramps, path=None):
    """What `prepare_charge_response` needs from a set of ramps (RampModels: segments, or chunks of one), small
    enough to keep when the ramps themselves are not: dict of ``median_ramp`` (ng, nr, nc; `exposure_median_ramp`),
    ``saturated`` (ng, nr, nc; integrations with the SATURATED flag per read) and ``integrations`` (their number).
    With ``path`` it is also saved there (npz). Summaries of parts of an exposure are joined by
    `combine_exposure_summaries`, so that an exposure too large for memory can be prepared in two passes"""
    sat = _flag('SATURATED')
    nsat = 0
    for r in ramps:
        nsat = nsat + ((np.asarray(r.groupdq) & sat) != 0).sum(0)
    out = dict(median_ramp=exposure_median_ramp(ramps).astype(np.float32), saturated=np.asarray(nsat, dtype=np.int64),
               integrations=int(sum(r.groupdq.shape[0] for r in ramps)))
    if path is not None:
        np.savez(path, **out)
    return out


def combine_exposure_summaries(summaries, path=None):
    """One `exposure_summary` from those of the parts of an exposure (dicts or npz paths): the median of the parts'
    median ramps weighted by their integrations, and the sums of their counts"""
    parts = []
    for x in summaries:
        if not isinstance(x, dict):
            with np.load(x) as z:
                x = {k: z[k] for k in ('median_ramp', 'saturated', 'integrations')}
        parts.append(x)
    counts = [int(x['integrations']) for x in parts]
    out = dict(median_ramp=_weighted_median([np.asarray(x['median_ramp']) for x in parts], counts).astype(np.float32),
               saturated=sum(np.asarray(x['saturated'], dtype=np.int64) for x in parts), integrations=int(sum(counts)))
    if path is not None:
        np.savez(path, **out)
    return out


def _flag(name):
    from stdatamodels.jwst.datamodels import dqflags
    return dqflags.pixel[name]


def prepare_charge_response(ramps, model, bad_flags=('DO_NOT_USE',), median_ramp=None, summary=None):
    """What `charge_response_step` fixes per exposure, from all its segments: the `ExposureState` of ``model`` on the
    median ramp, plus the reads at the calibration limit in most integrations (the saturation step's flags, by
    majority over integrations) or full. ``median_ramp``: (ng, nr, nc) to use instead of `exposure_median_ramp`.
    ``summary``: an `exposure_summary` (dict or npz path) of the whole exposure, used for the median ramp and the
    flags instead of ``ramps``, of which only the first one's pixel DQ and subarray are then read (for exposures
    whose ramps are not all in memory)"""
    if not isinstance(model, ChargeResponse):
        model = ChargeResponse.load(model)
    if summary is not None:
        summary = combine_exposure_summaries([summary])
        nsat, ntot = summary['saturated'], summary['integrations']
        if median_ramp is None:
            median_ramp = summary['median_ramp']
    Xmed = exposure_median_ramp(ramps) if median_ramp is None else np.asarray(median_ramp, dtype=float)
    bits = 0
    for b in bad_flags:
        bits |= _flag(b)
    bad = (np.asarray(ramps[0].pixeldq) & bits) != 0
    state = model.prepare(Xmed, bad=bad, origin=data_origin(ramps[0]), limit=np.inf)   # flagged: full pixels only
    if summary is None:
        sat = _flag('SATURATED')
        nsat, ntot = 0, 0
        for r in ramps:
            nsat = nsat + ((np.asarray(r.groupdq) & sat) != 0).sum(0)
            ntot += r.groupdq.shape[0]
    at_limit = np.cumsum(nsat > 0.5*ntot, axis=0) > 0              # (ng, nr, nc) reads, and every later one
    state.first_read = state.first_read | at_limit[0]
    state.flagged = state.flagged | at_limit[1:]
    offset = offset_pixels(model, state, bad)
    if offset.any():                                               # their levels must not enter the flows either
        again = model.prepare(Xmed, bad=bad | offset, origin=state.origin, limit=np.inf)
        again.first_read = again.first_read | at_limit[0]
        again.flagged = again.flagged | at_limit[1:]
        state = again
    state.offset = offset
    return model, state


def offset_pixels(model, state, bad, light_min=300.0, fraction=0.35, floor=100.0):
    """(nr, nc) lit pixels whose levels are not the charge of the integration. The first read is, over the trace, a
    fixed share of the first group difference (`read_weights.zero_group_ratio`; ~1 with one frame per group and no
    gap). A pixel that starts every integration far from that share (TRAPPIST-1, window row 14, column 125: ~20 kDN
    above it) has a level that does not say how much charge it collected, so no response curve can be read at it. Found:
    pixels off by more than ``fraction`` of their first group difference + ``floor`` DN, that collect more than
    ``light_min`` DN in it and are unflagged. ``bad``: pixels already known. None is looked for with one group, or when
    no column is suited to measure the share"""
    none = np.zeros(bad.shape, bool)
    if len(state.median_ramp) < 2:
        return none
    charge = model.correct(state.median_ramp, state)
    try:
        ratio = zero_group_ratio(state.median_ramp, charge, bad)
    except ValueError:
        return none
    lit = (charge[1] - charge[0] > light_min) & ~state.flagged[0] & ~state.flagged_reads()[0] & ~bad
    first = charge[1] - charge[0]
    with np.errstate(invalid='ignore'):
        return (np.abs(charge[0] - ratio*first) > fraction*np.abs(first) + floor) & lit


def exposure_coverage(model, state):
    """`ChargeResponse.coverage` at the highest unflagged level of each pixel in the exposure's median ramp, with that
    level as ``level``. It says which pixels rely on an extrapolation or on the shared curve alone; nothing is
    flagged"""
    X = np.where(state.flagged_reads(), -np.inf, np.nan_to_num(state.median_ramp))
    level = X.max(0)
    level = np.where(np.isfinite(level), level, 0.0)
    return dict(model.coverage(level, state.origin), level=level)


def _check_exposure(ramp):
    """warnings for exposures the model was not trained for"""
    nframes = ramp.meta.exposure.nframes or 1
    if nframes > 1:
        log.warning('Charge-response correction: groups average %d frames, but the model was trained on one frame per '
                    'group. The correction is applied to the averages and is approximate.', nframes)
    if ramp.data.shape[1] == 1:
        log.warning('Charge-response correction: one group per integration. Each read is taken back to charge with its '
                    "pixel's curve; the charge moved between pixels needs group differences and is not removed.")


def charge_response_step(ramp, model, state, refit_profile=False, spill_rows=2, spill_cols=1, exposure_flags=True):
    """The linearity step of the charge-response correction, on one segment (RampModel, corrected in place and
    returned): each integration's reads become `ChargeResponse.correct` of them. With ``exposure_flags``, the
    SATURATED flags become the exposure's: reads past the limit in most integrations, or after a fill, in every
    integration, and only those, the first read included. Like the JWST saturation step, only the SATURATED bit is
    set or cleared; every other flag of a read (DO_NOT_USE of AD_FLOOR, ...) stays. The neighbours of a flagged
    pixel within ``spill_rows`` rows and ``spill_cols`` columns get DO_NOT_USE from its first flagged read on
    (charge spilled past the limit is not modelled; 0 and 0 to switch off). The ZEROFRAME, when the exposure has one,
    is taken back to charge with the pixels' curves, as every first read; its zeros (bad or saturated) stay zero.
    The exposure's `offset_pixels` get DO_NOT_USE in the pixel DQ"""
    _check_exposure(ramp)
    sat, dnu = _flag('SATURATED'), _flag('DO_NOT_USE')
    data = ramp.data
    for i in range(data.shape[0]):
        data[i] = model.correct(np.asarray(data[i], dtype=float), state, refit_profile).astype(data.dtype)
    if ramp.meta.exposure.zero_frame and ramp.hasattr('zeroframe') and ramp.zeroframe is not None:
        zf = np.asarray(ramp.zeroframe)
        ramp.zeroframe = np.where(zf == 0, 0, model.linearize(zf, state.origin)).astype(zf.dtype)
    gdq = np.asarray(ramp.groupdq)
    reads = state.flagged_reads()                                  # (ng, nr, nc)
    if exposure_flags:
        gdq = gdq & ~np.array(sat, dtype=gdq.dtype)
        gdq |= np.where(reads, sat, 0).astype(gdq.dtype)[None]
    if spill_rows or spill_cols:
        guard = model.spill_guard(reads, spill_rows, spill_cols)
        gdq |= np.where(guard, dnu, 0).astype(gdq.dtype)[None]
    ramp.groupdq = gdq
    if state.offset is not None and state.offset.any():
        log.warning('Charge-response correction: %d lit pixel(s) start each integration at a level that is not their '
                    'charge and get DO_NOT_USE: (row, column) %s', state.offset.sum(),
                    [(int(r), int(c)) for r, c in zip(*np.where(state.offset))][:10])
        pdq = np.asarray(ramp.pixeldq)
        ramp.pixeldq = pdq | np.where(state.offset, dnu, 0).astype(pdq.dtype)
    ramp.meta.cal_step.linearity = 'COMPLETE'
    if hasattr(ramp, 'add_history_entry'):
        ramp.add_history_entry(CHARGE_RESPONSE_HISTORY)
    else:
        ramp.history.append(CHARGE_RESPONSE_HISTORY)
    return ramp
