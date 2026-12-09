"""Light inside the pixels from a fitted trace profile, so that charge sharing can follow where the trace centre sits
within a pixel.

Per column, the light along the rows is a core plus wings with a common centre c:
    f(y) = A1 N(y; c, s1) + A2 N(y; c, s2),   s2 >= s1,
fitted to the pixel-integrated light (integrals over [r - 1/2, r + 1/2], erf), weighted by photon + read noise; A1,
A2 are solved linearly for each (c, s1, s2). Pixels with no valid group difference (full from the start) are left out
of the fit, so the profile fills them in. The light per unit length at the edge between rows r and r + 1 is f(r + 1/2),
rescaled per column so that the profile's pixel integrals match the observed column sum.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf

RN = 7.0


def _pix(c, s, r):
    a = (r + 0.5 - c)/(np.sqrt(2)*s)
    b = (r - 0.5 - c)/(np.sqrt(2)*s)
    return 0.5*(erf(a) - erf(b))


def _dens(c, s, y):
    return np.exp(-0.5*((y - c)/s)**2)/(np.sqrt(2*np.pi)*s)


def fit_column(F, w):
    """F: light per row (nr), w: weights (0 = unused). Returns (c, s1, s2, A1, A2) or None."""
    r = np.arange(len(F), dtype=float)
    if (w > 0).sum() < 6 or (F*(w > 0)).sum() < 300:
        return None
    use = w > 0
    c0 = (F*use*r).sum()/(F*use).sum()

    def lin(p):
        c, s1, ds = p
        s2 = s1 + ds
        B = np.stack([_pix(c, s1, r), _pix(c, s2, r)], -1)
        Bw = B*w[:, None]
        A = np.linalg.lstsq(Bw, F*w, rcond=None)[0]
        return A, B

    def res(p):
        A, B = lin(p)
        return (B @ A - F)*w
    sol = least_squares(res, [c0, 0.7, 1.5], bounds=([0, 0.15, 0.0], [len(F) - 1, 4.0, 10.0]))
    A, _ = lin(sol.x)
    c, s1, ds = sol.x
    return c, s1, s1 + ds, A[0], A[1]


def profile_edges(F, ok):
    """F (nr, nc) light per pixel, ok (ng-1, nr, nc). Returns (edge (nr, nc): light density at the edge between row r
    and r+1, model (nr, nc): profile pixel integrals, params (nc, 5) with nan where not fitted)."""
    nr, nc = F.shape
    r = np.arange(nr, dtype=float)
    valid = ok.sum(0) > 0
    edge = np.full((nr, nc), np.nan)
    model = np.full((nr, nc), np.nan)
    par = np.full((nc, 5), np.nan)
    for j in range(nc):
        w = np.where(valid[:, j], 1/np.sqrt(np.maximum(F[:, j], 0) + 2*RN**2), 0)
        p = fit_column(F[:, j], w)
        if p is None:
            continue
        c, s1, s2, A1, A2 = p
        par[j] = p
        m = A1*_pix(c, s1, r) + A2*_pix(c, s2, r)
        e = A1*_dens(c, s1, r + 0.5) + A2*_dens(c, s2, r + 0.5)
        tot = F[valid[:, j], j].sum()/max(m[valid[:, j]].sum(), 1e-9)
        model[:, j] = m*tot
        edge[:, j] = e*tot
    return edge, model, par
