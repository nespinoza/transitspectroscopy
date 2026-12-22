"""Charge response of an infrared detector pixel: per-pixel linearisation and charge moving between pixels.

Intuition. A pixel of an H2RG-type detector stores the charge its light makes, and the voltage read out (the recorded
level X, in DN) falls behind that charge as the pixel fills: its capacitance grows. That is the non-linearity, and it
acts last, at the read. Before it, two things change where the charge ends up:

1. Where the charge is collected. A fuller pixel has a shallower well, so the boundary between two pixels moves
   towards the fuller one and the emptier neighbour collects light that would have fallen on the fuller one. With a
   steep trace profile this moves the most light along the cross-dispersion axis ("edge" terms, driven by the light
   per unit length at each boundary).
2. Where the charge goes after collection. Part of a pixel's new charge reaches its neighbours (coupling at +-1 and
   +-2 rows and +-1 column, growing with the level), more of it once the pixel nears full ("onset" terms), and some of
   it drifts one way along each axis ("drift" terms).

Every term conserves charge: what one pixel loses its neighbours gain. The correction therefore takes each read's
recorded level back to charge through the pixel's own curve, and removes, from each group difference, the charge the
model says moved in or out during it:

    Q_p(X)   = X [1 + c(X) + f_p(min(X, cap_p))]        c(X) = sum_n c_n (X / scale)^n,  shared by every pixel
                                                         f_p   = sum_j a_pj (X - k_j)_+ / 1e4, each pixel's own term
    G_k      = Q(X_k+1) - Q(X_k) - M_k                  M_k = sum_t theta_t T_t(X, F, I) : charge moved into the pixel
    ramp_k   = Q(X_0) + sum_{j < k} G_j                 the corrected ramp, as a linearity step returns it

The flow terms T_t use the levels at the middle of each group interval, clipped at a ceiling (above it the law was not
trained), each pixel's light F (its mean group difference over the valid ones) and, for the edge terms, the light per
unit length at each boundary along the profile axis, I, from a two-Gaussian trace profile fitted per column. Which
group differences are valid (no pixel within reach at the ceiling or full) and the profile shape are fixed once per
exposure from the median ramp, so they cannot switch from integration to integration; each integration's own group
differences give its light.

Everything is generic: an instrument supplies the coefficients (`ChargeResponse`, saved as a FITS reference file),
the axis along which its trace profile runs, and where its pixel terms sit on the detector. The terms available are in
`TERMS`; a coefficient of 0 (or a term left out) switches it off.

This module only needs NumPy (and SciPy for the profile fit, Astropy for the reference file); the JWST adapter is in
``transitspectroscopy.jwst_references``.
"""

from dataclasses import dataclass, field

import numpy as np

__all__ = ['ChargeResponse', 'TERMS', 'term_arrays', 'valid_differences', 'pixel_light', 'full_pixels',
           'edge_light', 'ExposureState']


# ---------------------------------------------------------------------------------------------------------- helpers

def _shift(a, dr, dc):
    """a[..., r + dr, c + dc] placed at [..., r, c]; zero where that pixel is outside the array"""
    out = np.zeros_like(a)
    nr, nc = a.shape[-2:]
    rs, re = max(0, -dr), min(nr, nr - dr)
    cs, ce = max(0, -dc), min(nc, nc - dc)
    if rs < re and cs < ce:
        out[..., rs:re, cs:ce] = a[..., rs + dr:re + dr, cs + dc:ce + dc]
    return out


def full_pixels(X, fraction=0.5, level=25e3):
    """(ng-1, nr, nc) True from the group difference in which a pixel is full: its new charge falls below
    ``fraction`` of its first group difference while its level is above ``level`` (a partial fill counts)"""
    dX = np.diff(X, axis=0)
    return np.cumsum((dX < fraction*np.maximum(dX[:1], 1)) & (X[:-1] > level), axis=0) > 0


def valid_differences(X, ceiling=5e4, reach=6, reach_cols=1, fraction=0.5, level=25e3):
    """(ng-1, nr, nc) group differences the flow law may use, from a median ramp X (ng, nr, nc): no pixel within
    ``reach`` rows and ``reach_cols`` columns (itself included) has passed ``ceiling`` by the end of the difference
    or is full (`full_pixels`), and none of the earlier ones was invalid"""
    nbmax = X.copy()
    full = full_pixels(X, fraction, level)
    near = full.copy()
    for dr in range(-reach, reach + 1):
        for dc in range(-reach_cols, reach_cols + 1):
            if dr or dc:
                nbmax = np.maximum(nbmax, _shift(X, dr, dc))
                near |= _shift(full, dr, dc)
    ok = np.cumprod(nbmax[1:] < ceiling, axis=0).astype(bool)
    return ok & np.cumprod(~near, axis=0).astype(bool)


def pixel_light(X, ok):
    """(nr, nc) light per pixel: mean group difference over the valid ones; a pixel with none takes its first"""
    dX = np.diff(X, axis=-3)
    n = ok.sum(0)
    return np.where(n > 0, (dX*ok).sum(-3)/np.maximum(n, 1), dX[..., 0, :, :])


def edge_light(F):
    """(nr, nc) light per unit length at the boundary between row r and r + 1 from the pixels' light alone (a
    parabola through four pixels, limited to the range of the two that share the boundary); the fallback where no
    trace profile is fitted"""
    Fq, Fpp, Fqq = _shift(F, 1, 0), _shift(F, -1, 0), _shift(F, 2, 0)
    e = (7*(F + Fq) - (Fpp + Fqq))/12
    return np.clip(e, np.minimum(F, Fq), np.maximum(F, Fq))


# ------------------------------------------------------------------------------------------- trace profile (rows)

def _pix(c, s, r):
    from scipy.special import erf
    return 0.5*(erf((r + 0.5 - c)/(np.sqrt(2)*s)) - erf((r - 0.5 - c)/(np.sqrt(2)*s)))


def _dens(c, s, y):
    return np.exp(-0.5*((y - c)/s)**2)/(np.sqrt(2*np.pi)*s)


def fit_profile_column(F, w):
    """two Gaussians with a common centre, f(y) = A1 N(y; c, s1) + A2 N(y; c, s2), fitted to a column's pixel
    integrals F (weights w, 0 = unused). Returns (c, s1, s2, A1, A2) or None"""
    from scipy.optimize import least_squares
    r = np.arange(len(F), dtype=float)
    if (w > 0).sum() < 6 or (F*(w > 0)).sum() < 300:
        return None
    use = w > 0
    c0 = (F*use*r).sum()/(F*use).sum()

    def lin(p):
        c, s1, ds = p
        B = np.stack([_pix(c, s1, r), _pix(c, s1 + ds, r)], -1)
        return np.linalg.lstsq(B*w[:, None], F*w, rcond=None)[0], B

    def res(p):
        A, B = lin(p)
        return (B @ A - F)*w
    sol = least_squares(res, [c0, 0.7, 1.5], bounds=([0, 0.15, 0.0], [len(F) - 1, 4.0, 10.0]))
    A, _ = lin(sol.x)
    c, s1, ds = sol.x
    return c, s1, s1 + ds, A[0], A[1]


def profile_shapes(F, valid, read_noise=7.0):
    """per column, the fitted profile's pixel integrals and boundary densities for unit total light over the valid
    pixels (``valid``: (nr, nc), or (ng-1, nr, nc): a pixel with any valid group difference): (model (nr, nc),
    edge (nr, nc), params (nc, 5)); NaN where no fit"""
    valid = valid.any(0) if valid.ndim == 3 else valid
    nr, nc = F.shape
    r = np.arange(nr, dtype=float)
    model, edge, par = np.full((nr, nc), np.nan), np.full((nr, nc), np.nan), np.full((nc, 5), np.nan)
    for j in range(nc):
        w = np.where(valid[:, j], 1/np.sqrt(np.maximum(F[:, j], 0) + 2*read_noise**2), 0)
        p = fit_profile_column(F[:, j], w)
        if p is None:
            continue
        c, s1, s2, A1, A2 = p
        m = A1*_pix(c, s1, r) + A2*_pix(c, s2, r)
        e = A1*_dens(c, s1, r + 0.5) + A2*_dens(c, s2, r + 0.5)
        norm = max(m[valid[:, j]].sum(), 1e-9)
        model[:, j], edge[:, j], par[j] = m/norm, e/norm, p
    return model, edge, par


def boundary_light(F, valid, shapes=None, read_noise=7.0):
    """(nr, nc) light per unit length at each row boundary: the fitted profile's density scaled to the column's light
    over the valid pixels (``shapes`` from `profile_shapes`, fixed per exposure, or fitted to F here), else
    `edge_light`"""
    if shapes is None:
        shapes = profile_shapes(F, valid, read_noise)
    _, edge, _ = shapes
    valid = valid.any(0) if valid.ndim == 3 else valid
    tot = np.where(valid, F, 0).sum(0)
    return np.where(np.isfinite(edge), edge*tot[None], edge_light(F))


# ------------------------------------------------------------------------------------------------------ flow terms

def _mid(a):
    return 0.5*(a[1:] + a[:-1])


def _sym(g, dr, dc):
    """charge g a pixel hands each of its two neighbours at +-(dr, dc), net: received minus sent"""
    return _shift(g, dr, dc) + _shift(g, -dr, -dc) - 2*g


def _edge(Xc, F, I, scale, X0, XW, m):
    um = (_mid(Xc)/scale)**m
    Im = _shift(I, -1, 0)
    return I[None]*(_shift(um, 1, 0) - um) + Im[None]*(_shift(um, -1, 0) - um)


def _couple(dr, dc):
    def f(Xc, F, I, scale, X0, XW, m):
        return _sym((_mid(Xc)/scale)**m*F[None], dr, dc)
    return f


def _onset(dr, dc):
    def f(Xc, F, I, scale, X0, XW, m):
        g = np.maximum(Xc - X0, 0)/XW
        return _sym(_mid(g**m)*F[None], dr, dc)
    return f


def _drift(dr, dc, kind):
    def f(Xc, F, I, scale, X0, XW, m):
        s = (Xc/scale)**m if kind == 'u' else (np.maximum(Xc - X0, 0)/XW)**m
        sf = _mid(s)*F[None]                                       # charge p sends to p + (dr, dc) per group
        return _shift(sf, -dr, -dc) - sf                             # received from p - (dr, dc), minus sent
    return f


# name: (function, power m). Rows are the profile axis.
TERMS = {}
for _m in (1, 2, 3):
    TERMS[f'edge_rows_m{_m}'] = (_edge, _m)
for _m in (1, 2):
    TERMS[f'couple_rows_m{_m}'] = (_couple(1, 0), _m)
    TERMS[f'couple_cols_m{_m}'] = (_couple(0, 1), _m)
    TERMS[f'couple_rows2_m{_m}'] = (_couple(2, 0), _m)
for _m in (1, 2, 3):
    TERMS[f'onset_rows_m{_m}'] = (_onset(1, 0), _m)
    TERMS[f'onset_cols_m{_m}'] = (_onset(0, 1), _m)
for _ax, (_dr, _dc) in (('rows', (1, 0)), ('cols', (0, 1))):
    for _m in (1, 2, 3):
        TERMS[f'drift_{_ax}_u{_m}'] = (_drift(_dr, _dc, 'u'), _m)
    for _m in (1, 2):
        TERMS[f'drift_{_ax}_g{_m}'] = (_drift(_dr, _dc, 'g'), _m)


def term_arrays(names, X, F, I, ceiling=5e4, scale=6e4, onset=36e3, onset_width=14e3):
    """{name: (ng-1, nr, nc)} flow terms of a ramp X (ng, nr, nc), light F and boundary light I (nr, nc)"""
    Xc = np.minimum(X, ceiling)
    return {n: TERMS[n][0](Xc, F, I, scale, onset, onset_width, TERMS[n][1]) for n in names}


# ------------------------------------------------------------------------------------------------------- the model

@dataclass
class ExposureState:
    """what is fixed once per exposure, from its median ramp: valid group differences, the same with every pixel
    given a light (profile fit), the trace profile shapes, the flagged group differences, the bad pixels and the
    pixels already flagged at the first read (``first_read``, (nr, nc); every difference of theirs is flagged), and
    the median ramp itself (``median_ramp``, (ng, nr, nc), recorded levels). ``offset``: (nr, nc) lit pixels whose
    levels are not their charge (`transitspectroscopy.jwst_references.offset_pixels`), None if not looked for"""
    valid: np.ndarray
    valid_light: np.ndarray
    shapes: tuple
    flagged: np.ndarray
    bad: np.ndarray
    origin: tuple
    crop: tuple = None
    first_read: np.ndarray = None
    median_ramp: np.ndarray = None
    offset: np.ndarray = None

    def flagged_reads(self):
        """(ng, nr, nc) flagged reads: read k + 1 where group difference k is flagged, read 0 where ``first_read``"""
        first = np.zeros_like(self.flagged[0]) if self.first_read is None else self.first_read
        return np.concatenate([first[None], self.flagged | first[None]], axis=0)


@dataclass
class ChargeResponse:
    """Coefficients of the charge response of a detector (see the module docstring).

    Parameters
    ----------
    curve : sequence of float
        c_n of the shared curve c(X) = sum_n c_n (X / scale)^n, n = 1, 2, ...
    flows : dict
        {term name (`TERMS`): coefficient}.
    pixel_knots : sequence of float, optional
        Knots k_j (DN) of each pixel's own term f_p.
    pixel_coeffs : numpy.ndarray, optional
        (nr, nc, nknots) a_pj of f_p, for the pixels of the window that starts at ``pixel_origin``.
    pixel_cap : numpy.ndarray, optional
        (nr, nc) level above which f_p is held constant (inf: never).
    pixel_origin : tuple of int
        (row, column) of the window's first pixel on the full detector (0-based).
    flow_window : tuple of int, optional
        (first row, last row + 1, first column, last column + 1) on the full detector (0-based) where the flow law
        applies: the pixels it was trained on. Valid group differences, light, profile and flows are computed there
        only (pixels outside it neither send nor receive charge; the linearisation applies everywhere). None: the
        whole array.
    scale, ceiling, onset, onset_width : float
        DN: level scale of the curve and the coupling/drift terms; level ceiling of the flow terms and of the valid
        group differences; level where the onset terms start and their width.
    reach, reach_cols : int
        Rows and columns within which a pixel at the ceiling or full invalidates a group difference.
    full_fraction, full_level : float
        A pixel is full once its group difference falls below this fraction of its first above this level (DN).
    profile_axis : {'rows', 'cols'}
        Detector axis along which the trace profile (and the edge terms) run.
    read_noise : float
        DN; weights the profile fit.
    calibration_limit : numpy.ndarray or float, optional
        Signal limit (raw DN, bias included) above which a pixel can no longer be calibrated (not physical
        saturation), as a map on the same window as the pixel terms, or one value.
    metadata : dict
        Provenance (instrument, detector, training set, ...).
    """
    curve: tuple
    flows: dict
    pixel_knots: tuple = ()
    pixel_coeffs: np.ndarray = None
    pixel_cap: np.ndarray = None
    pixel_origin: tuple = (0, 0)
    flow_window: tuple = None
    scale: float = 6e4
    ceiling: float = 5e4
    onset: float = 36e3
    onset_width: float = 14e3
    reach: int = 6
    reach_cols: int = 1
    full_fraction: float = 0.5
    full_level: float = 25e3
    profile_axis: str = 'rows'
    read_noise: float = 7.0
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        unknown = set(self.flows) - set(TERMS)
        if unknown:
            raise ValueError(f'unknown flow terms {sorted(unknown)}; known: {sorted(TERMS)}')
        if self.profile_axis not in ('rows', 'cols'):
            raise ValueError("profile_axis must be 'rows' or 'cols'")

    # ----------------------------------------------------------------------------------------- orientation
    def _in(self, a):
        return a if self.profile_axis == 'rows' else np.swapaxes(a, -1, -2)

    _out = _in

    def _window(self, a, shape, origin):
        """the part of a pixel-term map ``a`` that falls on data of ``shape`` (nr, nc) starting at ``origin`` (full
        detector, 0-based), in detector orientation; None where the data have no pixel term"""
        if a is None:
            return None, None
        r0, c0 = origin[0] - self.pixel_origin[0], origin[1] - self.pixel_origin[1]
        nr, nc = shape
        out = np.zeros((nr, nc) + a.shape[2:], dtype=float)
        has = np.zeros((nr, nc), bool)
        rs, cs = max(0, -r0), max(0, -c0)
        re, ce = min(nr, a.shape[0] - r0), min(nc, a.shape[1] - c0)
        if rs < re and cs < ce:
            out[rs:re, cs:ce] = a[rs + r0:re + r0, cs + c0:ce + c0]
            has[rs:re, cs:ce] = True
        return out, has

    def _crop(self, shape, origin):
        """(row slice, column slice) of data of ``shape`` (nr, nc) starting at ``origin`` inside the flow window"""
        if self.flow_window is None:
            return slice(0, shape[0]), slice(0, shape[1])
        r0, r1, c0, c1 = self.flow_window
        rs, re = max(0, r0 - origin[0]), min(shape[0], r1 - origin[0])
        cs, ce = max(0, c0 - origin[1]), min(shape[1], c1 - origin[1])
        if rs >= re or cs >= ce:
            raise ValueError('the data do not overlap the flow window of the model')
        return slice(rs, re), slice(cs, ce)

    # -------------------------------------------------------------------------------------- linearisation
    def linearize(self, X, origin=(0, 0)):
        """Q(X): recorded levels X (..., nr, nc), detector orientation, back to charge (DN), each pixel through the
        shared curve and its own term"""
        X = np.asarray(X, dtype=float)
        u = X/self.scale
        c = sum(cn*u**(n + 1) for n, cn in enumerate(self.curve))
        Q = X*(1 + c)
        if self.pixel_coeffs is not None and len(self.pixel_knots):
            a, has = self._window(self.pixel_coeffs, X.shape[-2:], origin)
            cap, _ = self._window(np.where(np.isfinite(self.pixel_cap), self.pixel_cap, np.inf)
                                  if self.pixel_cap is not None else np.full(self.pixel_coeffs.shape[:2], np.inf),
                                  X.shape[-2:], origin)
            if has.any():
                cap = np.where(has, cap, np.inf)
                Xc = np.minimum(X, cap)
                f = sum(a[..., j]*np.maximum(Xc - k, 0)/1e4 for j, k in enumerate(self.pixel_knots))
                Q = Q + X*f
        return Q

    def coverage(self, X, origin=(0, 0), margin=2e3):
        """How far the training of each pixel's own term covers the levels X (nr, nc; the highest one used per pixel,
        detector orientation). Returns a dict of (nr, nc) maps: ``code``, 0 trained up to X (within ``margin`` DN),
        1 trained below it only (the term is held at its last trained value), 2 no term (shared curve alone); and
        ``trained``, the highest trained level (DN; inf without a cap, 0 without a term). For information: the
        correction does not change with it and no pixel is flagged"""
        X = np.asarray(X, dtype=float)
        trained = np.zeros(X.shape)
        if self.pixel_coeffs is not None and len(self.pixel_knots):
            a, _ = self._window(self.pixel_coeffs, X.shape, origin)
            cap = (np.full(self.pixel_coeffs.shape[:2], np.inf) if self.pixel_cap is None
                   else np.where(np.isfinite(self.pixel_cap), self.pixel_cap, np.inf))
            trained = np.where((a != 0).any(-1), self._window(cap, X.shape, origin)[0], 0.0)
        code = np.where(trained == 0, 2, np.where(X > trained + margin, 1, 0)).astype(np.uint8)
        return dict(code=code, trained=trained)

    # ----------------------------------------------------------------------------------------- exposure
    def prepare(self, Xmed, bad=None, origin=(0, 0), limit=None, fit_profile=True):
        """`ExposureState` from the exposure's median ramp Xmed (ng, nr, nc; recorded levels, detector orientation).
        ``bad``: (nr, nc) pixels whose levels are replaced by their row neighbours' (median of the pixels 1 and 2
        columns away) wherever the flows read them. ``limit``: (nr, nc) or float, level at or above which a group
        difference is flagged (from that difference on; full pixels too; a pixel at it in the first read has that read
        and every difference flagged), in the levels of Xmed"""
        Xmed = np.asarray(Xmed, dtype=float)
        bad = np.zeros(Xmed.shape[-2:], bool) if bad is None else np.asarray(bad, bool)
        rs, cs = self._crop(Xmed.shape[-2:], origin)
        bad_w = bad[rs, cs]
        if len(Xmed) < 2:                                          # one read: only the pixels' own curves apply
            first = Xmed[0] >= (self.ceiling if limit is None else limit)
            none = np.zeros((0,) + Xmed.shape[-2:], bool)
            nonew = np.zeros((0,) + self._in(bad_w).shape, bool)
            return ExposureState(valid=nonew, valid_light=nonew, shapes=None, flagged=none, bad=bad_w,
                                 origin=tuple(origin), crop=(rs, cs), first_read=first, median_ramp=Xmed)
        Xf = self._in(_fix_bad(Xmed[:, rs, cs], bad_w))
        ok = valid_differences(Xf, self.ceiling, self.reach, self.reach_cols, self.full_fraction, self.full_level)
        okp = ok.copy()
        okp[0] |= ~ok.any(0)                                       # every pixel has a light: all enter the profile fit
        F = pixel_light(Xf, ok)
        shapes = profile_shapes(F, okp, self.read_noise) if fit_profile else None
        lim = self.ceiling if limit is None else limit
        full = np.zeros(Xmed[1:].shape, bool)
        full[:, rs, cs] = self._out(full_pixels(Xf, self.full_fraction, self.full_level))
        first = Xmed[0] >= lim                                     # past the limit at the first read already
        flagged = (np.cumsum((Xmed[1:] >= lim) | full, axis=0) > 0) | first
        return ExposureState(valid=ok, valid_light=okp, shapes=shapes, flagged=flagged, bad=bad_w, origin=tuple(origin),
                             crop=(rs, cs), first_read=first, median_ramp=Xmed)

    def charge_moved(self, X, state, refit_profile=False):
        """M (..., ng-1, nr, nc): charge moved into each pixel during each group difference of ramps X (..., ng, nr,
        nc; detector orientation), with what ``state`` fixes"""
        X = np.asarray(X, dtype=float)
        if X.shape[-3] < 2:                                         # one read: no group difference to correct
            return np.zeros(X.shape[:-3] + (0,) + X.shape[-2:])
        lead = X.shape[:-3]
        Xs = X.reshape((-1,) + X.shape[-3:])
        out = np.zeros((len(Xs), X.shape[-3] - 1) + X.shape[-2:])
        names = [n for n, v in self.flows.items() if v != 0]
        rs, cs = state.crop if state.crop is not None else (slice(None), slice(None))
        for i, Xi in enumerate(Xs):
            Xf = self._in(_fix_bad(Xi[:, rs, cs], state.bad))
            F = pixel_light(Xf, state.valid)
            I = boundary_light(F, state.valid_light, None if refit_profile else state.shapes, self.read_noise) \
                if any(n.startswith('edge') for n in names) else None
            T = term_arrays(names, Xf, F, I, self.ceiling, self.scale, self.onset, self.onset_width)
            out[i][:, rs, cs] = self._out(np.nan_to_num(sum(self.flows[n]*T[n] for n in names)) if names else 0.0)
        return out.reshape(lead + out.shape[1:])

    def correct(self, X, state, refit_profile=False):
        """corrected ramps (..., ng, nr, nc): Q(X_0) + the cumulated group differences of Q minus the charge moved"""
        Q = self.linearize(X, state.origin)
        M = self.charge_moved(X, state, refit_profile)
        cum = np.cumsum(M, axis=-3)
        return np.concatenate([Q[..., :1, :, :], Q[..., 1:, :, :] - cum], axis=-3)

    def spill_guard(self, flagged, rows=2, cols=1):
        """group differences of the neighbours (within ``rows`` rows and ``cols`` columns) of a flagged pixel, from
        its first flagged one on: the charge a pixel past the limit spills is not modelled"""
        g = flagged.copy()
        for dr in range(-rows, rows + 1):
            for dc in range(-cols, cols + 1):
                g |= _shift(flagged, dr, dc)
        return g & ~flagged

    # ------------------------------------------------------------------------------------------- file I/O
    def save(self, path, overwrite=True):
        """write the model as a FITS reference file"""
        import json
        from astropy.io import fits
        hdr = fits.Header()
        hdr['REFTYPE'] = 'CHARGERESPONSE'
        hdr['PROFAXIS'] = self.profile_axis
        hdr['PIXROW0'], hdr['PIXCOL0'] = int(self.pixel_origin[0]), int(self.pixel_origin[1])
        for key, val in zip(('FLWROW0', 'FLWROW1', 'FLWCOL0', 'FLWCOL1'), self.flow_window or (-1,)*4):
            hdr[key] = int(val)
        for k, key in (('scale', 'SCALE'), ('ceiling', 'CEILING'), ('onset', 'ONSET'), ('onset_width', 'ONSETW'),
                       ('reach', 'REACH'), ('reach_cols', 'REACHC'), ('full_fraction', 'FULLFRAC'),
                       ('full_level', 'FULLLEV'), ('read_noise', 'RNOISE')):
            hdr[key] = getattr(self, k)
        hdus = [fits.PrimaryHDU(header=hdr),
                fits.BinTableHDU.from_columns([fits.Column('n', 'J', array=np.arange(1, len(self.curve) + 1)),
                                               fits.Column('coeff', 'D', array=np.asarray(self.curve, float))],
                                              name='CURVE'),
                fits.BinTableHDU.from_columns([fits.Column('term', '24A', array=np.array(list(self.flows), dtype='U24')),
                                               fits.Column('coeff', 'D', array=np.array(list(self.flows.values()),
                                                                                        dtype=float))], name='FLOWS')]
        if self.pixel_coeffs is not None:
            hk = fits.Header()
            hk['KNOTS'] = json.dumps([float(k) for k in self.pixel_knots])
            hdus.append(fits.ImageHDU(np.moveaxis(np.asarray(self.pixel_coeffs, np.float32), -1, 0), header=hk,
                                      name='PIXEL_COEFFS'))
            cap = self.pixel_cap if self.pixel_cap is not None else np.full(self.pixel_coeffs.shape[:2], np.inf)
            hdus.append(fits.ImageHDU(np.where(np.isfinite(cap), cap, 0).astype(np.float32), name='PIXEL_CAP'))
        meta = json.dumps(self.metadata)
        hdus.append(fits.BinTableHDU.from_columns([fits.Column('json', f'{max(1, len(meta))}A',
                                                               array=np.array([meta]))], name='METADATA'))
        fits.HDUList(hdus).writeto(path, overwrite=overwrite)

    @classmethod
    def load(cls, path):
        import json
        from astropy.io import fits
        with fits.open(path) as h:
            hd = h[0].header
            kw = dict(scale=hd['SCALE'], ceiling=hd['CEILING'], onset=hd['ONSET'], onset_width=hd['ONSETW'],
                      reach=int(hd['REACH']), reach_cols=int(hd['REACHC']), full_fraction=hd['FULLFRAC'],
                      full_level=hd['FULLLEV'], read_noise=hd['RNOISE'], profile_axis=hd['PROFAXIS'],
                      pixel_origin=(int(hd['PIXROW0']), int(hd['PIXCOL0'])))
            win = tuple(int(hd.get(k, -1)) for k in ('FLWROW0', 'FLWROW1', 'FLWCOL0', 'FLWCOL1'))
            kw['flow_window'] = None if win[0] < 0 else win
            curve = tuple(float(x) for x in h['CURVE'].data['coeff'])
            flows = {str(t).strip(): float(c) for t, c in zip(h['FLOWS'].data['term'], h['FLOWS'].data['coeff'])}
            if 'PIXEL_COEFFS' in h:
                kw['pixel_knots'] = tuple(json.loads(h['PIXEL_COEFFS'].header['KNOTS']))
                kw['pixel_coeffs'] = np.moveaxis(h['PIXEL_COEFFS'].data.astype(float), 0, -1)
                cap = h['PIXEL_CAP'].data.astype(float)
                kw['pixel_cap'] = np.where(cap > 0, cap, np.inf)
            meta = json.loads(str(h['METADATA'].data['json'][0])) if 'METADATA' in h else {}
        return cls(curve=curve, flows=flows, metadata=meta, **kw)


def _fix_bad(X, bad):
    """levels of ``bad`` pixels replaced by the median of the pixels 1 and 2 columns away in the same row"""
    if not bad.any():
        return X
    nb = np.median(np.stack([_shift(X, 0, s) for s in (-2, -1, 1, 2)]), axis=0)
    return np.where(bad, nb, X)
