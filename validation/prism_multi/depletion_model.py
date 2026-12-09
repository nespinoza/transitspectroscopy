"""A collecting surface over the detector: each pixel is a well (its depletion region), and the charge arriving at a
point goes to the deepest well there. As a pixel fills, its well gets shallower, so its edges move towards it and its
neighbours collect part of the light falling on it (as in Fig. 10 of Argyriou et al. 2023, A&A 680, A96).

Surface. Pixel p, centred at (y_p, x_p), has the well
    S_p(y, x) = -D_p + (y - y_p)^2/A_y + (x - x_p)^2/A_x,         D_p = D_0 - h(u_p),  u = X/6e4,
the same depth law h for every pixel (h rises with stored charge). A point goes to the pixel with the lowest S_p.
With one curvature for all wells the edges stay straight (a power diagram). The edge between row neighbours p (row i)
and q (row i+1) sits at y_p + 1/2 + s, with
    s = (A_y/2) [D_p - D_q] = (A_y/2) [h(u_q) - h(u_p)]           (in pixels; s > 0: p's cell grows into q)
and likewise for column neighbours with A_x. Only H_y = (A_y/2) h and H_x = (A_x/2) h can be measured, so we fit
    H_y(u) = sum_m a_m u^m,     H_x(u) = r H_y(u)   (one shape; r = A_x/A_y, the well's aspect)   or both free.
Flow. In a group interval the light in the strip between the nominal and the moved edge changes pixel:
    dQ_p += sum_{q in 4-neighbours} I_pq(s) s_pq,
with I_pq the light per unit length at the edge. Pixel-integrated light F is reconstructed inside each pixel along the
edge's axis as a parabola conserving the pixel means (piecewise-parabolic, edge value (7(F_p + F_q) - (F_pp + F_qq))/12);
to first order I_pq is that edge value; 'exact' integrates the parabola over the moved strip. Charge is conserved by
construction (what p gains, q loses). Corners (diagonal neighbours) enter only at second order and are left out.
"""
import numpy as np

SC = 6e4


def shift(a, dr, dc):
    """a[..., r + dr, c + dc] at [..., r, c] (wraps; edges excluded by the pixel selection)."""
    return np.roll(np.roll(a, -dr, -2), -dc, -1)


def edge_light(F, axis):
    """Light per unit length at the edge between pixel p and its + neighbour along axis (rows: -2, cols: -1)."""
    dr, dc = (1, 0) if axis == -2 else (0, 1)
    Fq = shift(F, dr, dc)
    Fpp = shift(F, -dr, -dc)
    Fqq = shift(F, 2*dr, 2*dc)
    e = (7*(F + Fq) - (Fpp + Fqq))/12
    lo, hi = np.minimum(F, Fq), np.maximum(F, Fq)
    return np.clip(e, lo, hi)                                          # monotone limiter (no overshoot)


def strip_light(F, axis, s):
    """Light in the strip of width s past the edge between p and its + neighbour q along axis.
    s > 0: strip lies inside q (q's light, near its edge); s < 0: inside p. Parabola per pixel with edge values from
    edge_light and the pixel mean, integrated from the edge over |s|."""
    dr, dc = (1, 0) if axis == -2 else (0, 1)
    eR = edge_light(F, axis)                                           # p's + edge = q's - edge
    eL = shift(eR, -dr, -dc)                                           # p's - edge
    Fq = shift(F, dr, dc)
    eqR = shift(eR, dr, dc)                                            # q's + edge

    def integ(m, e_near, e_far, w):
        # parabola on [0, 1] from the near edge: f(t) = e_near + b t + c t^2 with mean m and f(1) = e_far
        c = 3*(e_near + e_far) - 6*m
        b = e_far - e_near - c
        return e_near*w + b*w**2/2 + c*w**3/3
    w = np.minimum(np.abs(s), 1.0)
    in_q = integ(Fq, eR, eqR, w)                                       # strip inside q, measured from the shared edge
    in_p = integ(F, eR, eL, w)                                         # strip inside p
    return np.where(s >= 0, in_q, in_p)


def depletion_terms(X, Fobs, M=3, weight='edge'):
    """Linear terms: z[axis][m] (ng-1, nr, nc) = sum over the two neighbours along the axis of I_edge (u_q^m - u_p^m),
    so that dQ_p += sum_m a_m z_rows[m] + r sum_m a_m z_cols[m]."""
    u = 0.5*(X[1:] + X[:-1])/SC
    out = {}
    for axis, name in ((-2, 'rows'), (-1, 'cols')):
        dr, dc = (1, 0) if axis == -2 else (0, 1)
        if weight == 'edge':
            Ip = edge_light(Fobs, axis)                                # edge with + neighbour
        else:
            Ip = 0.5*(Fobs + shift(Fobs, dr, dc))
        Im = shift(Ip, -dr, -dc)                                       # edge with - neighbour
        for m in range(1, M + 1):
            um = u**m
            out[(name, m)] = Ip[None]*(shift(um, dr, dc) - um) + Im[None]*(shift(um, -dr, -dc) - um)
    return out


def exact_flow(X, Fobs, a_rows, a_cols):
    """Net flow into each pixel per group interval for given H_y, H_x coefficients, integrating the light over the
    moved strips. Returns (flow, s_rows, s_cols) with s the shift of each pixel's + edge (pixels)."""
    u = 0.5*(X[1:] + X[:-1])/SC
    H = lambda a: sum(c*u**(m + 1) for m, c in enumerate(a))          # noqa: E731
    flow = np.zeros_like(u)
    shifts = {}
    for axis, a in ((-2, a_rows), (-1, a_cols)):
        dr, dc = (1, 0) if axis == -2 else (0, 1)
        h = H(a)
        s = shift(h, dr, dc) - h                                       # p's + edge moves into q by s
        light = np.stack([strip_light(Fobs, axis, sk) for sk in s])    # light in the strip
        f = np.sign(s)*light                                           # into p (s > 0: taken from q)
        flow += f - shift(f, -dr, -dc)                                 # p gains across + edge, loses across - edge
        shifts[axis] = s
    return flow, shifts[-2], shifts[-1]


KERNEL = [(0, 0), (1, 0), (0, 1), (1, 1)]                             # (n: rows beyond the edge, |l|: sideways)


def kernel_terms(X, Fobs, M=3, kernel=KERNEL):
    """Wells whose fields reach further: an edge between p and its + neighbour q moves by
        s = sum_{n, l} w_{n,l} [H(u at q + n steps on, l sideways) - H(u at p - n steps back, l sideways)],
    i.e. a fuller pixel pushes the edge away from itself, and so do (more weakly) the pixels behind and beside it.
    (n, l) = (0, 0) is the nearest-well model. Linear terms z[(axis, n, l, m)]; l > 0 sums both sides."""
    u = 0.5*(X[1:] + X[:-1])/SC
    out = {}
    for axis, name in ((-2, 'rows'), (-1, 'cols')):
        e = (1, 0) if axis == -2 else (0, 1)                            # step across the edge
        t = (0, 1) if axis == -2 else (1, 0)                            # step along the edge
        Ip = edge_light(Fobs, axis)[None]
        Im = shift(Ip, -e[0], -e[1])
        for m in range(1, M + 1):
            um = u**m
            for n, l in kernel:
                ls = (0,) if l == 0 else (l, -l)
                sp = 0.0
                for ll in ls:
                    fwd = shift(um, e[0]*(1 + n) + t[0]*ll, e[1]*(1 + n) + t[1]*ll)
                    back = shift(um, -e[0]*n + t[0]*ll, -e[1]*n + t[1]*ll)
                    sp = sp + (fwd - back)                             # move of p's + edge into q
                sm = shift(sp, -e[0], -e[1])                           # move of p's - edge into p
                out[(name, n, l, m)] = Ip*sp - Im*sm
    return out


def ipc_terms(X, Fobs, M=2):
    """Signal-dependent coupling of a pixel's own signal into its neighbours (interpixel-capacitance-like): pixel p
    hands g(u_p) F_p to each neighbour along the axis, whatever the neighbour's level (no contrast dependence).
    z[(axis, m)] = sum_q u_q^m F_q - 2 u_p^m F_p (conserving)."""
    u = 0.5*(X[1:] + X[:-1])/SC
    out = {}
    for axis, name in ((-2, 'rows'), (-1, 'cols')):
        e = (1, 0) if axis == -2 else (0, 1)
        for m in range(1, M + 1):
            g = u**m*Fobs[None]
            out[(name, m)] = shift(g, e[0], e[1]) + shift(g, -e[0], -e[1]) - 2*g
    return out
