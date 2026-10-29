"""Exchange coefficients between PRISM pixels, per pixel and against charge (prototype).

Extends wasp39_charge_sharing.py: the increments of pixel p are its photon charge lambda_p, its
classical non-linearity (per-pixel a2, shared a3, a4) and what it exchanges with its 8
neighbours q,

    sum_q kappa_pq E_pq,   E_pq = m_pq (Qbar_q - Qbar_p)/S,   m_pq = (r_p + r_q)/2,

with the exchange coefficient of the pair

    kappa_pq = f_o(c_pq) + (delta_p^o + delta_q^o)/2,   f_o(c) = sum_n beta_o,n c^n,

o the orientation of the pair (row: h, column: v, diagonal: d), c_pq = (Qbar_p + Qbar_q)/2/S
the pair's charge: a smooth function of charge (pixels of similar charge exchange alike) plus
a per-pixel deviation delta, with a Gaussian prior of width sigma (ridge; sigma = 0: none).
kappa_pq = kappa_qp, so the exchange conserves charge. Optionally a drift, charge moving along
+row (+column) at beta m_pq c_pq, also conserving. Linear in all of it (first-pass CRDS
charges and rates in E); lambda_p and a2_p are profiled out per pixel; everything else is
solved jointly (sparse design, dense normal matrix: ~6500 unknowns).

Tests: fitted on the out-of-transit median ramps of segment 1, the model (a2_p included; only
lambda refitted) predicts those of segment 4: chi2/dof there; per-pixel maps from segments 1
and 4 separately (reproducibility); transit depths per 0.04 um bin minus SOSS (fit on all out
of transit, lambda in transit with the rest fixed), as in wasp39_charge_sharing_bins.py.
  python wasp39_exchange_maps.py <cube.npy (wasp39_joint_fit.py)> <out prefix (.json, .npz)>
"""
import sys, json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from astropy.io import fits

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1]/'validation/runs/wasp39'
CRDS = Path.home()/'crds_cache/references/jwst/nirspec'
ROW0, COL0 = 9, 40                                   # corner of the cube in the subarray
cube = np.load(sys.argv[1], mmap_mode='r')
prefix = sys.argv[2]
nints, ngroups, nrows, ncols = cube.shape
npix = nrows*ncols
S, READ, GAIN, FLOOR = 1e4, 7.2, 1.41, 1e-4
segments = np.cumsum([0, 5400, 5400, 5350, 5350])
SAMPLES = {'seg1': np.arange(segments[0] + 1000, segments[1]),
           'seg4': np.arange(segments[3] + 1000, segments[4]),
           'in': np.arange(segments[2] + 500, segments[2] + 3500)}
SAMPLES['out'] = np.r_[SAMPLES['seg1'], SAMPLES['seg4']]
kept = np.load(RUNS/'prism/trunc_groups.npy')[ROW0:ROW0 + nrows, COL0:COL0 + ncols].astype(int)
lin = fits.getdata(CRDS/'jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)
lin = lin[:, 959 - 895 + ROW0:959 - 895 + ROW0 + nrows, 1024 + COL0:1024 + COL0 + ncols]
OFFSETS = [((0, -1), 0), ((0, 1), 0), ((-1, 0), 1), ((1, 0), 1),
           ((-1, -1), 2), ((-1, 1), 2), ((1, -1), 2), ((1, 1), 2)]
ORIENTATIONS = ('h', 'v', 'd')


def median_ramp(index):
    return np.concatenate([np.median(cube[index, :, :, c0:c0 + 40], axis=0)
                           for c0 in range(0, ncols, 40)], axis=-1).astype(float)


states = {s: median_ramp(i) for s, i in SAMPLES.items()}
crds = {s: sum(lin[k]*x**k for k in range(len(lin))) for s, x in states.items()}
TOP = 1.02*np.max(np.where(np.arange(ngroups)[:, None, None] < kept, states['out'], 0.))
use = np.arange(ngroups)[:, None, None] < kept
use[:, [0, -1]] = False
use[:, :, [0, -1]] = False
eq_k, eq_r, eq_c = np.nonzero(use)
n_eq = len(eq_k)
eq_pix = eq_r*ncols + eq_c
pixels, eq_local = np.unique(eq_pix, return_inverse=True)  # pixels with equations


def poly(x, j):
    u = np.clip(2*x/TOP - 1, -1, 1)
    return TOP/2*(np.cos(j*np.arccos(u)) - (-1.)**j)


def build(state, spec):
    """Design A (sparse, n_eq x unknowns), target y, weights w, local design L (n_eq x m),
    the ridge precision per unknown and the unknowns' names."""
    x, q = states[state], crds[state]
    zero = np.zeros((1,) + x.shape[1:])
    xz, qz = np.concatenate([zero, x]), np.concatenate([zero, q])
    pick = lambda a: a[eq_k, eq_r, eq_c]
    y = pick(np.diff(xz, axis=0))
    rate, mean_q = np.diff(qz, axis=0), (qz[1:] + qz[:-1])/2
    w = 1/pick((2*READ**2 + np.maximum(rate, 0)/GAIN)/len(SAMPLES[state])
               + (FLOOR*np.abs(rate))**2)
    first = 3 if spec['pixel_a2'] else 2
    dense = [pick(-np.diff(poly(xz, j), axis=0)) for j in range(first, 5)]
    names = [f'a{j}' for j in range(first, 5)]
    local = [np.ones(n_eq)] + ([pick(-np.diff(poly(xz, 2), axis=0))] if spec['pixel_a2'] else [])
    rows, cols, vals = [], [], []
    degree, drift, sigma = spec['charge_degree'], spec['drift'], spec['sigma']
    if degree is not None:
        n_dense = len(dense)
        dense += [np.zeros(n_eq) for _ in range(3*(degree + 1) + 2*drift)]
        names += [f'beta {o} c^{n}' for o in ORIENTATIONS for n in range(degree + 1)]
        names += ['drift v', 'drift h'][:2*drift]
        for (dy, dx), o in OFFSETS:
            qr, qc = eq_r + dy, eq_c + dx
            m = (rate[eq_k, eq_r, eq_c] + rate[eq_k, qr, qc])/2
            exchange = m*(mean_q[eq_k, qr, qc] - mean_q[eq_k, eq_r, eq_c])/S
            c = (mean_q[eq_k, qr, qc] + mean_q[eq_k, eq_r, eq_c])/2/S
            for n in range(degree + 1):
                dense[n_dense + o*(degree + 1) + n] += exchange*c**n
            if drift and dy:
                dense[n_dense + 3*(degree + 1)] += -dy*m*c
            if drift and dx:
                dense[n_dense + 3*(degree + 1) + 1] += -dx*m*c
            if sigma:
                base = len(dense)
                for pix in (eq_pix, qr*ncols + qc):
                    rows.append(np.arange(n_eq))
                    cols.append(base + o*npix + pix)
                    vals.append(exchange/2)
    n_dense = len(dense)
    A = sp.csr_matrix(np.stack(dense, -1)) if n_dense else sp.csr_matrix((n_eq, 0))
    ridge = np.zeros(n_dense)
    if sigma:
        D = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows),
                                                  np.concatenate(cols) - n_dense)),
                          shape=(n_eq, 3*npix))
        A = sp.hstack([A, D]).tocsr()
        ridge = np.r_[ridge, np.full(3*npix, 1/sigma**2)]
        names += [f'delta {o}' for o in ORIENTATIONS]
    return A, y, w, np.stack(local, -1), ridge, names


def profile(L, w):
    """Per pixel: the (pseudo-)inverse of L^T W L and the whitened block-diagonal L."""
    m = L.shape[1]
    sw = np.sqrt(w)
    Lw = L*sw[:, None]
    normal = np.zeros((len(pixels), m, m))
    np.add.at(normal, eq_local, Lw[:, :, None]*Lw[:, None, :])
    inverse = np.linalg.pinv(normal, rcond=1e-12)
    cols = (eq_local[:, None]*m + np.arange(m)).ravel()
    Lb = sp.csr_matrix((Lw.ravel(), (np.repeat(np.arange(n_eq), m), cols)),
                       shape=(n_eq, len(pixels)*m))
    blocks = sp.block_diag(list(inverse), format='csr')
    return Lb, blocks, sw, np.linalg.matrix_rank(normal, rtol=1e-12)


def fit(state, spec):
    A, y, w, L, ridge, names = build(state, spec)
    Lb, Minv, sw, rank = profile(L, w)
    Aw, yw = sp.diags(sw) @ A, y*sw
    PA = Aw - Lb @ (Minv @ (Lb.T @ Aw))
    Py = yw - Lb @ (Minv @ (Lb.T @ yw))
    normal = (PA.T @ PA).toarray() + np.diag(ridge)
    theta = np.linalg.solve(normal, PA.T @ Py) if len(ridge) else np.zeros(0)
    error = np.sqrt(np.diag(np.linalg.inv(normal))) if len(ridge) else np.zeros(0)
    residual = Py - PA @ theta
    local = (Minv @ (Lb.T @ (yw - Aw @ theta))).reshape(len(pixels), -1)
    dof = n_eq - rank.sum() - np.sum(ridge == 0)
    a2 = local[:, 1] if spec['pixel_a2'] else None
    return dict(theta=theta, error=error, names=names, a2=a2, lam=local[:, 0],
                chi2_dof=float(residual @ residual/max(dof, 1)), A_shape=A.shape)


def predict(state, spec, result):
    """lambda per pixel and chi2 of the state with everything but lambda from the result."""
    A, y, w, L, _, _ = build(state, spec)
    r = y - A @ result['theta'] if len(result['theta']) else y.copy()
    if spec['pixel_a2']:
        r = r - L[:, 1]*result['a2'][eq_local]
    sw_sum = np.bincount(eq_local, w)
    lam = np.bincount(eq_local, w*r)/sw_sum
    res = r - lam[eq_local]
    chi2 = np.bincount(eq_local, w*res**2)
    k = np.bincount(eq_local)
    out = {'all': float(chi2.sum()/np.sum(k - 1))}
    for kk in (2, 3, 4, 5):
        sel = k == kk
        out[f'{kk} groups'] = float(chi2[sel].sum()/max(np.sum(k[sel] - 1), 1))
    return lam, out


def column_depths(lam_in, lam_out):
    """Column sums (rows 10-20) of lambda in and out of transit, per cube column."""
    li, lo = np.zeros(npix), np.zeros(npix)
    li[pixels], lo[pixels] = lam_in, lam_out
    return li.reshape(nrows, ncols)[1:12].sum(0), lo.reshape(nrows, ncols)[1:12].sum(0)


def soss_bins(li, lo):
    spec = np.load(RUNS/'prism/spec_trunccrds_seg001.npz')
    wl = np.full(ncols, np.nan)
    for c in range(ncols):
        i = np.nonzero(spec['x'] == c + COL0)[0]
        if len(i):
            wl[c] = spec['wavelengths'][i[0]]
    soss = {o: np.load(RUNS/f'soss/spectrum_self_ld_order{o}.npz') for o in (1, 2)}
    depth = {round(e, 2): d for o in (2, 1) for e, d in zip(soss[o]['edges'][:-1],
                                                            soss[o]['depth'])}
    out = {}
    for lo_b, hi_b in ((0.86, 1.70), (1.70, 2.06)):
        diffs = []
        for e in np.round(np.arange(0.60, 2.0801, 0.04), 2):
            if e < lo_b - 1e-9 or e >= hi_b - 1e-9 or not np.isfinite(depth.get(e, np.nan)):
                continue
            m = (wl >= e) & (wl < e + 0.04)
            if m.any():
                diffs.append(1e6*((1 - li[m].sum()/lo[m].sum()) - depth[e]))
        d = np.array(diffs)
        out[f'{lo_b}-{hi_b}'] = dict(n=len(d), mean=float(d.mean()), rms=float(d.std()))
    return out


def pixel_maps(spec, result):
    """Per-pixel maps (row, column): a2, c1 = g'(0) and c2/c1 (power series of g at 0), and
    delta per orientation with its error (NaN where absent)."""
    names, theta = result['names'], result['theta']
    shared = {j: theta[names.index(f'a{j}')] if f'a{j}' in names else 0. for j in (2, 3, 4)}
    a2 = np.full(npix, np.nan)
    a2[pixels] = result['a2'] if spec['pixel_a2'] else shared[2]
    a3, a4 = shared[3], shared[4]
    c1 = 1 - 4*a2 + 9*a3 - 16*a4
    c2 = (4*a2 - 24*a3 + 80*a4)/TOP
    maps = dict(a2=a2, c1=c1, c2_over_c1=c2/c1)
    if spec['sigma']:
        n0 = len(theta) - 3*npix
        for i, o in enumerate(ORIENTATIONS):
            maps[f'delta_{o}'] = theta[n0 + i*npix:n0 + (i + 1)*npix]
            maps[f'delta_{o}_error'] = result['error'][n0 + i*npix:n0 + (i + 1)*npix]
    return {k: np.asarray(v, dtype=float).reshape(nrows, ncols) for k, v in maps.items()}


MODELS = {
    'pixel a2, no exchange': dict(pixel_a2=True, charge_degree=None, drift=False, sigma=0),
    'pixel a2 + kappa_o': dict(pixel_a2=True, charge_degree=0, drift=False, sigma=0),
    'pixel a2 + kappa_o(c), degree 1': dict(pixel_a2=True, charge_degree=1, drift=False,
                                            sigma=0),
    'pixel a2 + kappa_o(c), degree 2': dict(pixel_a2=True, charge_degree=2, drift=False,
                                            sigma=0),
    'pixel a2 + kappa_o(c) 2 + drift': dict(pixel_a2=True, charge_degree=2, drift=True,
                                            sigma=0)}
for sigma in (0.003, 0.01, 0.03, 0.1):
    MODELS[f'pixel a2 + kappa_o(c) 2 + drift + delta_p, sigma {sigma}'] = dict(
        pixel_a2=True, charge_degree=2, drift=True, sigma=sigma)
    MODELS[f'shared a2 + kappa_o(c) 2 + drift + delta_p, sigma {sigma}'] = dict(
        pixel_a2=False, charge_degree=2, drift=True, sigma=sigma)
MODELS['shared a2 + kappa_o(c) 2 + drift'] = dict(pixel_a2=False, charge_degree=2, drift=True,
                                                  sigma=0)

results, arrays = {}, {}
charge_last = np.take_along_axis(crds['out'], np.clip(kept - 1, 0, None)[None], 0)[0]
arrays.update(kept=kept, charge_last=charge_last, crds_c1=lin[1],
              crds_c2_over_c1=lin[2]/lin[1], top=TOP)
print(f'{n_eq} equations, {len(pixels)} pixels; TOP {TOP:.0f} DN', flush=True)
for name, spec in MODELS.items():
    one = fit('seg1', spec)
    _, test = predict('seg4', spec, one)
    four = fit('seg4', spec)
    out = fit('out', spec)
    lam_in, _ = predict('in', spec, out)
    li, lo = column_depths(lam_in, out['lam'])
    bins = soss_bins(li, lo)
    shared = {n: (float(v), float(e)) for n, v, e in zip(out['names'], out['theta'],
                                                         out['error'])
              if not n.startswith('delta')}
    results[name] = dict(spec=spec, chi2_dof_fit_seg1=one['chi2_dof'],
                         chi2_dof_seg4_from_seg1=test,
                         shared_out=shared, bins_minus_soss=bins,
                         lambda_in_columns=li.tolist(), lambda_out_columns=lo.tolist())
    tag = name.replace(' ', '_').replace(',', '').replace('(', '').replace(')', '')
    for state, res in (('seg1', one), ('seg4', four), ('out', out)):
        for k, v in pixel_maps(spec, res).items():
            arrays[f'{tag}|{state}|{k}'] = v
    if spec['sigma']:
        d1, d4 = (pixel_maps(spec, r) for r in (one, four))
        for o in ORIENTATIONS:
            good = (d1[f'delta_{o}_error'] < 0.5*spec['sigma'])
            corr = np.corrcoef(d1[f'delta_{o}'][good], d4[f'delta_{o}'][good])[0, 1] \
                if good.sum() > 2 else np.nan
            results[name][f'delta_{o} seg1 vs seg4'] = dict(
                constrained_pixels=int(good.sum()), correlation=float(corr))
    print(f'{name:62s} fit seg1 {one["chi2_dof"]:8.1f}; seg4 from seg1 {test["all"]:8.1f} '
          f'(2/3/4/5 groups {test["2 groups"]:.1f} {test["3 groups"]:.1f} '
          f'{test["4 groups"]:.1f} {test["5 groups"]:.1f}); bins - SOSS rms '
          f'{bins["0.86-1.7"]["rms"]:4.0f} / {bins["1.7-2.06"]["rms"]:4.0f}', flush=True)
    if spec['sigma']:
        print('    seg1 vs seg4 delta correlation (pixels with error < sigma/2): '
              + ', '.join(f'{o} {results[name][f"delta_{o} seg1 vs seg4"]["correlation"]:.2f}'
                          f' ({results[name][f"delta_{o} seg1 vs seg4"]["constrained_pixels"]})'
                          for o in ORIENTATIONS), flush=True)
    print('    ' + '; '.join(f'{n} {v:.4f}+-{e:.4f}' for n, (v, e) in shared.items()),
          flush=True)
with open(prefix + '.json', 'w') as f:
    json.dump(results, f, indent=1, default=float)
np.savez_compressed(prefix + '.npz', **arrays)
