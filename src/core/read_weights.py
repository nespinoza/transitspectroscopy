"""Rates per integration from every read, the zero group included, weighted by how well each one measures a transit.

Intuition. When a star dims by a fraction, every read of a pixel dims by the same fraction: the zero group (the charge
collected before the first read) and each group difference after it count the same light. An ordinary ramp fit uses the
group differences only, and weights them by noise. In a bright pixel noise is not the main error: the response near
full is, because a read taken where the response is slightly wrong dims by a slightly wrong amount in every
integration, and averaging does not help. The zero group is the read at the lowest level, so it is the best calibrated
one, but it carries the reset noise and any bias left by the reset. The rate of a pixel is therefore

    rate = w_0 (Z - b_row(t))/a + sum_k w_k G_k          (DN per group; divided by the group time at the end)

    Z      the zero group, linearised;  G_k  the group differences of the corrected ramp
    a      charge of the zero group over that of a group difference (its exposure is shorter)
    b_row  drift in time of the rows' reset level, from columns without light, zero at the exposure's median ramp
    w_k    1/variance of the depth measured from read k alone, normalised: response error (from training transits, by
           level), noise averaged over the time series, and for the zero group the bias left by the reset

The weights are fixed once per exposure from its median ramp. Pixels near a pixel past its limit exchange charge with
it, so the pixels of one column within reach of the same flagged pixel (a unit) share one set of weights, those of the
flagged pixel's levels, and drop the same reads. Any other pixel is a unit of its own.

A read lost in one integration (a jump) is replaced by its value in the exposure's median ramp, shifted by what the
pixel's remaining reads say: otherwise the rate would step by the static difference between its reads.
"""
import json
from dataclasses import dataclass, field

import numpy as np

__all__ = ['ReadErrors', 'ReadWeights', 'zero_group_ratio', 'weight_sources', 'zero_group_guard', 'read_weights',
           'prepare_read_weights', 'reset_level', 'smooth_level', 'weighted_rates']


@dataclass
class ReadErrors:
    """Errors of each kind of read, measured on training transits.

    Parameters
    ----------
    zero_knots, group_knots : sequence of float
        Levels (DN, at the end of the read) where the response errors are given; linear in between, constant outside.
    zero_own, zero_region, group_own, group_region : sequence of float
        Relative error of the response to a change of light, for the zero group and for a group difference, in a pixel
        with its own weights and in a unit that shares a flagged pixel's.
    bias_sd, bias_mean : float
        DN per pixel: scatter between pixels and common part of the zero group's bias.
    noise_scale, noise_scale_zero : float
        Variance measured / expected for every read, and the zero group's on top of it.
    read_noise, reset_noise : float
        DN per read and per reset, of the expected variance.
    metadata : dict
        Provenance (instrument, training set, ...).
    """
    zero_knots: tuple
    zero_own: tuple
    zero_region: tuple
    group_knots: tuple
    group_own: tuple
    group_region: tuple
    bias_sd: float = 0.0
    bias_mean: float = 0.0
    noise_scale: float = 1.0
    noise_scale_zero: float = 1.0
    read_noise: float = 7.0
    reset_noise: float = 27.0
    metadata: dict = field(default_factory=dict)

    _SCALARS = (('bias_sd', 'BIASSD'), ('bias_mean', 'BIASMEAN'), ('noise_scale', 'NOISESC'),
                ('noise_scale_zero', 'NOISESCZ'), ('read_noise', 'RNOISE'), ('reset_noise', 'RSTNOISE'))

    def __post_init__(self):
        for kind in ('zero', 'group'):
            x = np.asarray(getattr(self, kind + '_knots'), dtype=float)
            if x.ndim != 1 or len(x) < 1 or (np.diff(x) <= 0).any():
                raise ValueError(f'{kind}_knots must increase')
            for unit in ('own', 'region'):
                y = np.asarray(getattr(self, f'{kind}_{unit}'), dtype=float)
                if y.shape != x.shape or not (np.isfinite(y) & (y >= 0)).all():
                    raise ValueError(f'{kind}_{unit} must hold one finite, non-negative value per knot')

    def response(self, levels, region):
        """relative response error of the reads that end at ``levels`` (ng, ...; the first is the zero group), for
        units that share a flagged pixel's weights (``region``, bool (...)) or not"""
        out = np.empty(np.shape(levels), dtype=float)
        for k in range(len(out)):
            kind = 'zero' if k == 0 else 'group'
            x = getattr(self, kind + '_knots')
            out[k] = np.where(region, np.interp(levels[k], x, getattr(self, kind + '_region')),
                              np.interp(levels[k], x, getattr(self, kind + '_own')))
        return out

    def save(self, path, overwrite=True):
        """write as a FITS reference file"""
        from astropy.io import fits
        hdr = fits.Header()
        hdr['REFTYPE'] = 'READERRORS'
        for name, key in self._SCALARS:
            hdr[key] = float(getattr(self, name))
        hdus = [fits.PrimaryHDU(header=hdr)]
        for kind in ('zero', 'group'):
            hdus.append(fits.BinTableHDU.from_columns(
                [fits.Column(n, 'D', array=np.asarray(getattr(self, f'{kind}_{a}'), dtype=float))
                 for n, a in (('level', 'knots'), ('own', 'own'), ('region', 'region'))], name=kind.upper()))
        meta = json.dumps(self.metadata)
        hdus.append(fits.BinTableHDU.from_columns(
            [fits.Column('json', f'{max(1, len(meta))}A', array=np.array([meta]))], name='METADATA'))
        fits.HDUList(hdus).writeto(path, overwrite=overwrite)

    @classmethod
    def load(cls, path):
        """read a file written by `save`"""
        from astropy.io import fits
        with fits.open(path) as h:
            if h[0].header.get('REFTYPE') != 'READERRORS':
                raise ValueError(f'{path} is not a read-error reference file')
            kw = {name: float(h[0].header[key]) for name, key in cls._SCALARS}
            for kind in ('zero', 'group'):
                for n, a in (('level', 'knots'), ('own', 'own'), ('region', 'region')):
                    kw[f'{kind}_{a}'] = tuple(float(v) for v in h[kind.upper()].data[n])
            kw['metadata'] = json.loads(str(h['METADATA'].data['json'][0]))
        return cls(**kw)


@dataclass
class ReadWeights:
    """What `prepare_read_weights` fixes for an exposure: ``weights`` (ng, nr, nc; zero group first, sum 1, or 0 where
    a pixel has no usable read), ``expected`` (ng, nr, nc; each read's rate in the median ramp, DN per group),
    ``ratio`` (the zero group's charge over a group difference's), ``faint`` (nr, nc; pixels that measure the rows'
    reset level), ``reset`` ((nr,) their level in the median ramp) and ``guarded`` (nr, nc; zero groups not used
    because they do not look like light)"""
    weights: np.ndarray
    expected: np.ndarray
    ratio: float
    faint: np.ndarray
    reset: np.ndarray
    guarded: np.ndarray


def zero_group_ratio(levels, charge, bad=None, level_max=30e3, light_min=2e3):
    """charge of the zero group over the first group difference's: median over the columns that stay below
    ``level_max`` DN by the second read and collect more than ``light_min`` DN per group, of the ratio of column sums.
    levels, charge : (ng, nr, nc) recorded and corrected median ramp."""
    good = np.isfinite(levels[:2]).all(0) & np.isfinite(charge[:2]).all(0)
    if bad is not None:
        good &= ~bad
    zero = np.where(good, charge[0], 0).sum(0)
    first = np.where(good, charge[1] - charge[0], 0).sum(0)
    use = (np.where(good, levels[1], -np.inf).max(0) < level_max) & (first > light_min)
    if not use.any():
        raise ValueError('no column is bright enough and far enough from full to measure the zero group ratio; '
                         'give zero_ratio')
    return float(np.median(zero[use]/first[use]))


def weight_sources(zero, sources, rows=2, cols=1):
    """(rr, cc, region): the pixel whose levels set each pixel's weights: the brightest (``zero``, (nr, nc)) of the
    flagged pixels ``sources`` within ``rows`` rows and ``cols`` columns, or the pixel itself (``region`` False)"""
    nr, nc = zero.shape
    q = np.pad(np.where(sources, np.nan_to_num(zero), -np.inf), ((rows, rows), (cols, cols)),
               constant_values=-np.inf)
    off = np.array([(dr, dc) for dr in range(-rows, rows + 1) for dc in range(-cols, cols + 1)])
    near = np.stack([q[rows + dr:rows + dr + nr, cols + dc:cols + dc + nc] for dr, dc in off])
    best = near.argmax(0)
    region = np.isfinite(near.max(0))
    r, c = np.mgrid[:nr, :nc]
    return np.where(region, r + off[best, 0], r), np.where(region, c + off[best, 1], c), region


def zero_group_guard(charge, ratio, fraction=0.35, floor=100.0):
    """(nr, nc) zero groups that are not light: further than ``fraction`` of the first group difference + ``floor``
    DN from it in the median ramp"""
    first = charge[1] - charge[0]
    with np.errstate(invalid='ignore'):
        return ~(np.abs(charge[0]/ratio - first) <= fraction*np.abs(first) + floor)


def read_weights(levels, charge, flagged, sources, errors, depth, leverage, ratio, bad=None, spill_rows=2,
                 spill_cols=1):
    """(ng, nr, nc) weights of the zero group and the group differences, normalised (0 where no read is usable).

    levels, charge : (ng, nr, nc) recorded and corrected median ramp.
    flagged : (ng, nr, nc) bool, reads not used (zero group, then group differences).
    sources : (nr, nc) bool, pixels past their own limit at some read: pixels around them share their weights.
    errors : ReadErrors.
    depth : transit depth. leverage : sum over the integrations of (transit shape - its mean)^2, the shape 0 out of
        transit and 1 at its deepest: noise alone gives the depth a variance of one integration's over the leverage.
    ratio : `zero_group_ratio`. bad : (nr, nc) pixels left out of the units."""
    ng, nr, nc = levels.shape
    if not (0 < depth < 1 and leverage > 0):
        raise ValueError('depth must be between 0 and 1, and leverage positive')
    good = np.isfinite(levels).all(0) & np.isfinite(charge).all(0)
    if bad is not None:
        good &= ~bad
    light = np.where(good, np.concatenate([charge[:1]/ratio, np.diff(charge, axis=0)]), 0)
    noise2 = np.concatenate([(errors.reset_noise**2 + np.where(good, charge[:1], 0).clip(0))/ratio**2,
                             2*errors.read_noise**2 + light[1:].clip(0)])
    rr, cc, region = weight_sources(levels[0], sources, spill_rows, spill_cols)
    _, c = np.mgrid[:nr, :nc]
    key = (c*nr*nc + rr*nc + cc)[good]                              # one column's pixels with one source: a unit
    unique, unit = np.unique(key, return_inverse=True)
    n = len(unique)
    npix = np.bincount(unit, minlength=n).astype(float)

    def total(a):
        return np.stack([np.bincount(unit, weights=x[good].astype(float), minlength=n) for x in a])

    top = np.nan_to_num(levels[:, rr, cc])[:, good]                 # the same in every pixel of a unit
    response = errors.response(top, region[good])
    first = np.unique(unit, return_index=True)[1]
    var = (depth*response[:, first]*total(light))**2 + errors.noise_scale*total(noise2)/leverage \
        * np.where(np.arange(ng) == 0, errors.noise_scale_zero, 1.0)[:, None]
    var[0] += depth**2*(npix*errors.bias_sd**2 + (npix*errors.bias_mean)**2)
    w = np.where(total(flagged) > 0, 0, 1/np.maximum(var, 1e-12))
    out = np.zeros((ng, nr, nc))
    out[:, good] = w[:, unit]
    return _normalise(out)


def _normalise(w):
    s = w.sum(0)
    return np.where(s > 0, w/np.where(s > 0, s, 1), 0)


def prepare_read_weights(levels, charge, flagged, sources, errors, depth, leverage, bad=None, zero_ratio=None,
                         spill_rows=2, spill_cols=1, guard_fraction=0.35, guard_floor=100.0, faint_max=600.0,
                         faint_edge=8, faint_min=16):
    """`ReadWeights` of an exposure from its median ramp (arguments as in `read_weights`, all oriented with the trace
    along the columns). ``faint_max``: DN of light after the zero group below which a whole column measures the rows'
    reset level; ``faint_edge`` columns at each side are not used, and with fewer than ``faint_min`` columns the reset
    level is not corrected"""
    levels, charge = np.asarray(levels, dtype=float), np.asarray(charge, dtype=float)
    ng = len(levels)
    if ng < 2:
        raise ValueError('the read weights need at least two reads')
    bad = np.zeros(levels.shape[1:], bool) if bad is None else np.asarray(bad, bool)
    bad = bad | ~np.isfinite(levels).all(0) | ~np.isfinite(charge).all(0)
    ratio = zero_group_ratio(levels, charge, bad) if zero_ratio is None else float(zero_ratio)
    w = read_weights(levels, charge, flagged, sources, errors, depth, leverage, ratio, bad, spill_rows, spill_cols)
    guarded = zero_group_guard(charge, ratio, guard_fraction, guard_floor) & ~bad
    w[0][guarded] = 0
    w = _normalise(w)
    light = np.where(bad, -np.inf, levels[-1] - levels[0])
    cols = (light.max(0) < faint_max) & (~bad).any(0)
    cols[:faint_edge] = False
    cols[len(cols) - faint_edge:] = False
    faint = ~bad & cols[None] & ~flagged.any(0)
    if cols.sum() < faint_min:
        faint[:] = False
    expected = np.concatenate([charge[:1]/ratio, np.diff(charge, axis=0)])
    return ReadWeights(weights=w, expected=np.where(bad, 0, expected), ratio=ratio, faint=faint,
                       reset=reset_level(charge[None], faint)[0], guarded=guarded)


def reset_level(ramps, faint):
    """(nint, nr) level each row was reset to, per integration: the median over its ``faint`` pixels of the zero group
    minus its own light, estimated from the light after it; 0 where a row has none.
    ramps : (nint, ng, nr, nc), corrected"""
    out = np.zeros((len(ramps), faint.shape[0]))
    k = ramps.shape[1] - 1
    for r in np.where(faint.any(1))[0]:
        zero, last = (np.asarray(ramps[:, j, r][:, faint[r]], dtype=float) for j in (0, k))
        out[:, r] = np.nan_to_num(np.nanmedian(zero - (last - zero)/k, axis=1))
    return out


def smooth_level(level, window):
    """running mean over ``window`` integrations (first axis), shorter at the ends"""
    n = len(level)
    half = max(int(window), 1)//2
    s = np.concatenate([np.zeros((1,) + level.shape[1:]), np.cumsum(level, axis=0)])
    lo, hi = np.maximum(np.arange(n) - half, 0), np.minimum(np.arange(n) + half + 1, n)
    return (s[hi] - s[lo])/(hi - lo).reshape((-1,) + (1,)*(level.ndim - 1))


def weighted_rates(ramps, state, valid=None, drift=None, gain=1.0, read_noise=0.0, reset_noise=0.0):
    """Rates per integration (DN per group) of corrected ramps with the weights of ``state`` (`ReadWeights`).

    ramps : (nint, ng, nr, nc) corrected ramps, DN.
    valid : same shape, bool: the zero group, then the group differences, usable in that integration (default all).
    drift : (nint, nr) DN, reset level of the rows relative to the exposure's median ramp, taken off the zero group.
    gain : e/DN, read_noise : DN per read, reset_noise : DN per reset (scalars or (nr, nc)), for the variances.

    Returns a dict of (nint, nr, nc) arrays: ``rate`` (NaN with no usable read), ``var_poisson``, ``var_rnoise`` (reset
    noise included) and ``replaced`` (weight of the reads replaced by their expected value)."""
    nint, ng, nr, nc = ramps.shape
    w0, m = state.weights, state.expected
    rate = np.full((nint, nr, nc), np.nan)
    vp, vr = np.full_like(rate, np.nan), np.full_like(rate, np.nan)
    replaced = np.zeros_like(rate)
    target = (w0*m).sum(0)
    for i in range(nint):
        x = np.asarray(ramps[i], dtype=float)
        reads = np.concatenate([x[:1], np.diff(x, axis=0)])
        if drift is not None:
            reads[0] -= drift[i][:, None]
        reads[0] /= state.ratio
        ok = np.isfinite(reads)
        if valid is not None:
            ok &= valid[i]
        w = np.where(ok, w0, 0)
        s = w.sum(0)
        has = s > 0
        w = np.where(has, w/np.where(has, s, 1), 0)
        reads = np.where(ok, reads, 0)
        rate[i] = np.where(has, (w*reads).sum(0) + target - (w*m).sum(0), np.nan)
        replaced[i] = np.where(has, w0.sum(0) - s, 0)
        # Every electron counts once in the interval it was collected in; each read's noise enters two differences:
        collected = np.concatenate([w[:1]**2*reads[:1]/state.ratio, w[1:]**2*reads[1:]])
        coeff = np.concatenate([w[:1]/state.ratio, w[1:]])
        coeff[:-1] -= w[1:]
        vp[i] = np.where(has, collected.clip(0).sum(0)/gain, np.nan)
        vr[i] = np.where(has, read_noise**2*(coeff**2).sum(0) + (reset_noise*w[0]/state.ratio)**2, np.nan)
    return dict(rate=rate, var_poisson=vp, var_rnoise=vr, replaced=replaced)
