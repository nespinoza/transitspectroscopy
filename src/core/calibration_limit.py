"""Calibration limit: the signal above which a pixel's reads can no longer be calibrated.

Intuition. A pipeline's "saturation" threshold decides which reads enter the ramp fit. What matters for a transit
depth is not where a pixel physically stops (its clamp, where the recorded level stops rising) but how far below it the
response can still be calibrated: close to the clamp the recorded level bends sharply and pixel-to-pixel, and the
charge model no longer follows it. On NIRSpec PRISM, flagging reads 2-12 kDN below each pixel's clamp changes transit
depths by < 20 ppm, while within 1 kDN of it they move by 60-400 ppm. So the limit is each pixel's measured clamp minus
a margin. For pixels never seen to fill, the clamp is predicted from an existing saturation reference: where both
exist, that reference is a fixed fraction of the measured clamp for most pixels (`clamp_factor`: a line through the
origin fitted to the pixels that follow it most tightly), so reference / factor stands for the clamp. Without such a
reference they get one value that keeps the measured pixels clear of their clamps.

Only the pixel itself is flagged. The JWST saturation step also flags the pixels around a saturated one; with a
charge model that follows the charge moving into neighbours, those reads are good.

The clamp of a pixel is measured on the sky, from the median ramps (raw DN, bias included, as the saturation step
compares) of exposures in which the pixel filled: its highest raw level once full (`full_pixels` of the recorded
levels), median over exposures.

Generic: arrays only. `measure_clamps` takes any number of median ramps of one detector window; `clamp_factor`
relates them to a saturation reference; `calibration_limit` turns the clamps into the limit map.
"""
import numpy as np

from .charge_response import full_pixels

__all__ = ['exposure_clamps', 'measure_clamps', 'clamp_factor', 'calibration_limit']


def exposure_clamps(raw, levels=None, fraction=0.5, level=25e3):
    """(nr, nc) clamp (raw DN) of the pixels that filled in one exposure, NaN elsewhere.

    raw : (ng, nr, nc) median ramp in raw DN (bias included).
    levels : (ng, nr, nc) the same ramp as recorded levels (bias removed) for the fill rule; default ``raw - raw[0]``.
    """
    raw = np.asarray(raw, dtype=float)
    lev = raw - raw[:1] if levels is None else np.asarray(levels, dtype=float)
    full = full_pixels(lev, fraction, level).any(0)
    return np.where(full, raw.max(0), np.nan)


def measure_clamps(exposures, exclude=None):
    """(nr, nc) median over exposures of each pixel's clamp, NaN where no exposure filled it. ``exposures``: list of
    `exposure_clamps` maps (one detector window); ``exclude``: (nr, nc) pixels to leave unmeasured (e.g. hot)"""
    stack = np.stack([np.asarray(e, dtype=float) for e in exposures])
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            out = np.nanmedian(stack, axis=0)
    if exclude is not None:
        out = np.where(exclude, np.nan, out)
    return out


def clamp_factor(reference, clamps, clip=3.0, max_iter=50):
    """Factor f of ``reference = f x clamp``: a least-squares line through the origin fitted to the pixels with a
    measured clamp that follow it most tightly. Pixels further than ``clip`` x the robust scatter (1.4826 MAD of the
    residuals of the kept pixels) from the line are dropped and the fit repeated until the set no longer changes.

    reference : (nr, nc) values of an existing saturation reference (same units and zero point as the clamps).
    clamps : (nr, nc) measured clamps, NaN where not measured.
    Returns (f, info): info has ``used`` (boolean map of the pixels kept), ``n_used``, ``n_measured``, ``scatter``
    (of reference - f x clamp over the kept pixels, reference units) and ``error`` (standard error of f).
    """
    ref, cl = np.asarray(reference, dtype=float), np.asarray(clamps, dtype=float)
    m = np.isfinite(ref) & np.isfinite(cl)
    if m.sum() < 3:
        raise ValueError('fewer than 3 pixels with a clamp and a reference value')
    x, y = cl[m], ref[m]
    keep = np.ones(x.size, dtype=bool)
    f = np.median(y/x)                                               # start: robust to a one-sided tail
    for it in range(max_iter + 1):
        res = y - f*x
        sig = 1.4826*np.median(np.abs(res[keep] - np.median(res[keep])))
        new = np.abs(res - np.median(res[keep])) <= clip*max(sig, 1e-12)
        if it and (new == keep).all():
            break
        keep = new
        f = np.sum(x[keep]*y[keep])/np.sum(x[keep]**2)
    res = y[keep] - f*x[keep]
    used = np.zeros(m.shape, dtype=bool)
    used[m] = keep
    info = dict(factor=float(f), n_used=int(keep.sum()), n_measured=int(m.sum()), scatter=float(res.std()),
                error=float(res.std()/np.sqrt(np.sum(x[keep]**2))), used=used)
    return float(f), info


def calibration_limit(clamps, margin=2e3, spread_factor=2.0, default=None, predicted=None):
    """Limit map (raw DN) from measured clamps: clamp - margin where measured. Elsewhere, in this order:
    ``predicted`` - margin where a predicted clamp is given and finite (e.g. a saturation reference divided by its
    `clamp_factor`); ``default``; or, if None, median clamp - margin - spread_factor x the pixel-to-pixel spread of
    the clamps (1.4826 MAD), so that a pixel whose clamp was not measured is no closer to it than a measured one.
    Returns (limit, info dict)"""
    clamps = np.asarray(clamps, dtype=float)
    m = np.isfinite(clamps)
    if default is None:
        if not m.any():
            raise ValueError('no measured clamp: give a default limit')
        cm = clamps[m]
        spread = 1.4826*np.median(np.abs(cm - np.median(cm)))
        default = np.median(cm) - margin - spread_factor*spread
        info = dict(median_clamp=float(np.median(cm)), spread=float(spread))
    else:
        info = {}
    limit = np.where(m, clamps - margin, default)
    n_pred = 0
    if predicted is not None:
        p = np.broadcast_to(np.asarray(predicted, dtype=float), clamps.shape)
        use = ~m & np.isfinite(p)
        limit = np.where(use, p - margin, limit)
        n_pred = int(use.sum())
    info.update(margin=float(margin), default=float(default), measured=int(m.sum()), predicted=n_pred)
    return limit, info
