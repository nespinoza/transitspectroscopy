"""Charge-sharing + classical non-linearity model of the PRISM ramps (prototype).

Each pixel p collects the charge Q = g(x) (x: counts above bias; g(0) = 0 at the reset, one
group before group 0), with a classical non-linearity shared by all pixels,

    g(x) = base(x) + sum_{j=2..d} a_j P_j(x),   P_j(x) = (T/2)(T_j(u) - T_j(-1)),

(base: the raw counts, or the CRDS correction of each pixel), and its increments are its own
photon charge lambda_p plus what it exchanges with its 8 neighbours q,

    Q_pk - Q_p(k-1) = lambda_p + sum_q kappa_d(pq) m_pq,k (Qbar_q,k - Qbar_p,k)/S,

m_pq,k = (r_p + r_q)/2 the local charge per group, Qbar the mean charge in the interval, S =
1e4 DN, and kappa_d for the row, column and diagonal neighbours: a fuller pixel pushes the
charge arriving near it to its neighbours. The exchange is antisymmetric in p, q, so charge is
conserved. With r and Qbar from the data (CRDS-corrected; the exchange is a small term), the
model is linear in (lambda_p, a_j, kappa); lambda_p is profiled out per pixel.

Fitted on the out-of-transit median ramps of the groups kept (wasp39_truncation.py) of rows
10-20 (neighbours from rows 9-21), the shared parameters from the even columns; tested on the
odd columns (residuals), and on transit depths: lambda in transit over lambda out of transit,
per pixel, per row and summed over the column (the charge that moves cancels in neither, but
lambda is the charge before it moves). Test 1 cuts columns 145-200 (5 groups kept) to 2.
  python wasp39_charge_sharing.py <cube.npy (wasp39_joint_fit.py)> <out.json>
"""
import sys, json
from pathlib import Path
import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1]/'validation/runs/wasp39/prism'
CRDS = Path.home()/'crds_cache/references/jwst/nirspec'
ROW0, COL0 = 9, 40                                   # corner of the cube in the subarray
cube = np.load(sys.argv[1], mmap_mode='r')
out_json = sys.argv[2]
nints, ngroups, nrows, ncols = cube.shape
S, READ, GAIN, FLOOR = 1e4, 7.2, 1.41, 1e-4
segments = np.cumsum([0, 5400, 5400, 5350, 5350])
inside = np.arange(segments[2] + 500, segments[2] + 3500)
outside = np.r_[segments[0] + 1000:segments[1], segments[3] + 1000:segments[4]]
kept = np.load(RUNS/'trunc_groups.npy')[ROW0:ROW0 + nrows, COL0:COL0 + ncols].astype(int)
lin = fits.getdata(CRDS/'jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)
lin = lin[:, 959 - 895 + ROW0:959 - 895 + ROW0 + nrows, 1024 + COL0:1024 + COL0 + ncols]


def median_ramp(index):
    return np.concatenate([np.median(cube[index, :, :, c0:c0 + 40], axis=0)
                           for c0 in range(0, ncols, 40)], axis=-1)


states = {'out': median_ramp(outside), 'in': median_ramp(inside)}
counts = {'out': len(outside), 'in': len(inside)}
crds = {s: sum(lin[k]*x**k for k in range(len(lin))) for s, x in states.items()}
TOP = 1.02*np.max(np.where(np.arange(ngroups)[:, None, None] < kept, states['out'], 0.))
NEIGHBOURS = {  # kernels: row (left/right), column and diagonals, or column/diagonals split
    'symmetric': ([((0, -1), 0), ((0, 1), 0), ((-1, 0), 1), ((1, 0), 1), ((-1, -1), 2),
                   ((-1, 1), 2), ((1, -1), 2), ((1, 1), 2)], 3),
    'up/down': ([((0, -1), 0), ((0, 1), 0), ((-1, 0), 1), ((1, 0), 2), ((-1, -1), 3),
                 ((-1, 1), 3), ((1, -1), 4), ((1, 1), 4)], 5)}


def basis(x, degree, first=2):
    u = 2*x/TOP - 1
    if degree < first:
        return np.zeros(x.shape + (0,))
    return np.stack([TOP/2*(np.cos(j*np.arccos(np.clip(u, -1, 1))) - (-1.)**j)
                     for j in range(first, degree + 1)], -1)


def system(state, k_used, degree, base, kernel, pixel_a2=False):
    """Per pixel (rows 1..nrows-2 of the cube): target y (k), shared design D (k, p), weights
    and local design L (k, m): lambda, and a2 of the pixel if pixel_a2."""
    x, q = states[state], crds[state]                        # (group, row, column)
    zero = np.zeros((1,) + x.shape[1:])
    xz, qz = np.concatenate([zero, x]), np.concatenate([zero, q])   # reset at index 0
    b = xz if base == 'raw' else qz
    increments = np.diff(b, axis=0)                          # (group, row, column)
    design = [-np.diff(basis(xz, degree, 3 if pixel_a2 else 2), axis=0)]  # to the right side
    local = [np.ones_like(increments)]
    if pixel_a2:
        local.append(-np.diff(basis(xz, 2), axis=0)[..., 0])
    local = np.stack(local, -1)
    if kernel:
        rate = np.diff(qz, axis=0)                           # first-pass charge per group
        mean_q = (qz[1:] + qz[:-1])/2
        pairs, nk = NEIGHBOURS[kernel[0]]
        charge_terms = kernel[1]
        terms = np.zeros(increments.shape + (nk*(1 + charge_terms),))
        for (dy, dx), d in pairs:
            shifted_q = np.roll(mean_q, (-dy, -dx), axis=(1, 2))
            shifted_r = np.roll(rate, (-dy, -dx), axis=(1, 2))
            exchange = (rate + shifted_r)/2*(shifted_q - mean_q)/S
            terms[..., d] += exchange
            if charge_terms:  # kappa growing with the pair's mean charge
                terms[..., nk + d] += exchange*(shifted_q + mean_q)/2/S
        design.append(terms)
    design = np.concatenate(design, -1)
    variance = (2*READ**2 + np.maximum(np.diff(qz, axis=0), 0)/GAIN)/counts[state] \
        + (FLOOR*np.abs(np.diff(qz, axis=0)))**2
    use = np.arange(ngroups)[:, None, None] < k_used
    use[:, [0, -1]] = False
    use[:, :, [0, -1]] = False
    return increments, design, np.where(use, 1/variance, 0.), local


def project(values, w, local):
    """values minus their per-pixel weighted fit by the local columns (profiled out)."""
    lw = local*w[..., None]
    normal = np.einsum('grcm,grcn->rcmn', lw, local)
    inverse = np.linalg.pinv(normal)
    if values.ndim == 3:
        coef = np.einsum('rcmn,grcn,grc->rcm', inverse, lw, values)
        return values - np.einsum('grcm,rcm->grc', local, coef), coef
    coef = np.einsum('rcmn,grcn,grcp->rcmp', inverse, lw, values)
    return values - np.einsum('grcm,rcmp->grcp', local, coef), coef


def fit_shared(state, k_used, degree, base, kernel, columns, pixel_a2=False):
    y, d, w, local = system(state, k_used, degree, base, kernel, pixel_a2)
    w = w*columns[None, None, :]
    yc, _ = project(y, w, local)
    dc, _ = project(d, w, local)
    normal = np.einsum('grcp,grc,grcq->pq', dc, w, dc)
    vector = np.einsum('grcp,grc,grc->p', dc, w, yc)
    if normal.size == 0:
        return np.zeros(0)
    return np.linalg.solve(normal, vector)


def lambdas(state, k_used, degree, base, kernel, params, pixel_a2=False, a2=None):
    """lambda per pixel and the residuals of the increments under the shared parameters
    (with a2 given, e.g. from out of transit, it is fixed rather than fitted)."""
    y, d, w, local = system(state, k_used, degree, base, kernel, pixel_a2)
    r = y - (d @ params if params.size else 0.)
    if pixel_a2 and a2 is not None:
        r = r - local[..., 1]*a2[None]
        local = local[..., :1]
    res, coef = project(r, w, local)
    lam = np.where(w.sum(0) > 0, coef[..., 0], np.nan)
    a2_fit = coef[..., 1] if local.shape[-1] > 1 else a2
    return lam, np.where(w > 0, res, np.nan), w, a2_fit


def evaluate(name, k_used, degree, base, kernel, pixel_a2=False):
    train = (np.arange(ncols) + COL0) % 2 == 0
    params = fit_shared('out', k_used, degree, base, kernel, train, pixel_a2)
    lam_out, res, w, a2 = lambdas('out', k_used, degree, base, kernel, params, pixel_a2)
    # In transit, the pixel's a2 is that of out of transit (the calibration):
    lam_in, _, _, _ = lambdas('in', k_used, degree, base, kernel, params, pixel_a2, a2)
    test = ~train[None, None, :] & (w > 0)
    dof = test.sum() - (1 + pixel_a2)*(test.any(0)).sum()
    chi2 = np.nansum(np.where(test, res**2*w, 0.))/max(dof, 1)
    rel = np.where(test, res/np.abs(lam_out)[None], np.nan)
    out = dict(params=params.tolist(), chi2_dof_test=float(chi2))
    rows = slice(10 - ROW0, 21 - ROW0)
    out['lambda_in_columns'] = np.nansum(lam_in[rows], 0).tolist()
    out['lambda_out_columns'] = np.nansum(lam_out[rows], 0).tolist()
    for label, rows in (('row 15', [15]), ('rows 14, 16', [14, 16]), ('rows 12-13, 17-18',
                                                                       [12, 13, 17, 18])):
        rr = [r - ROW0 for r in rows]
        out[f'rms % rate {label}'] = float(1e2*np.sqrt(np.nanmean(rel[:, rr]**2)))
    for label, c0, c1 in (('columns 88-126', 88, 126), ('columns 150-189', 150, 189),
                          ('columns 66-80', 66, 80)):
        cs = slice(c0 - COL0, c1 + 1 - COL0)
        rows = slice(10 - ROW0, 21 - ROW0)
        li, lo = lam_in[rows, cs], lam_out[rows, cs]
        ok = np.isfinite(li) & np.isfinite(lo)
        out[f'depth {label} column sum'] = float(1e6*(1 - li[ok].sum()/lo[ok].sum()))
        out[f'depth {label} rows 13-17'] = [float(1e6*(1 - np.nansum(lam_in[r - ROW0, cs])
                                                       / np.nansum(lam_out[r - ROW0, cs])))
                                            for r in range(13, 18)]
    print(f'{name:44s} chi2/dof {chi2:9.1f}; rms % rate r15 {out["rms % rate row 15"]:.3f} '
          f'r14/16 {out["rms % rate rows 14, 16"]:.3f}; kappa '
          + (' '.join(f'{p:.4f}' for p in params[degree - 1 - pixel_a2:]) if kernel else '-'),
          flush=True)
    for label in ('columns 88-126', 'columns 66-80', 'columns 150-189'):
        print(f'    depth {label}: sum {out[f"depth {label} column sum"]:6.0f}; rows 13-17 '
              + ' '.join(f'{v:6.0f}' for v in out[f'depth {label} rows 13-17']))
    return out


results = {}
print('groups kept (wasp39_truncation.py); reference depth, columns 88-126: masked 22015, '
      'CRDS cut 22296; columns 150-189 (5 groups): per-pixel self 21683, CRDS 21746')
KERNELS = [False, ('up/down', 1)]
cut = kept.copy()
cut[:, 145 - COL0:201 - COL0] = np.minimum(cut[:, 145 - COL0:201 - COL0], 2)
for pixel_a2 in (False, True):
    for degree in (3, 4):
        for kernel in KERNELS:
            name = (f'raw + {"pixel a2 + " if pixel_a2 else ""}shared degree {degree}'
                    + (f' + sharing {kernel}' if kernel else ''))
            results[name] = evaluate(name, kept, degree, 'raw', kernel, pixel_a2)
            results['test 1 | ' + name] = evaluate(name + ' | 145-200 cut to 2', cut, degree,
                                                   'raw', kernel, pixel_a2)
with open(out_json, 'w') as f:
    json.dump(results, f, indent=1)
