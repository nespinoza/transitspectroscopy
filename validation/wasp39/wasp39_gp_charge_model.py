"""Non-linearity + charge migration with coefficients that are Gaussian processes (prototype).

All the groups of every pixel are used (none cut). The increments of the collected charge of
pixel p, Q = g_p(x) (x: counts above bias, g_p(0) = 0 at the reset, one group before group 0),

    g_p(x) = x + sum_{j=2..4} a_j(p) P_j(x),   P_j(x) = (T/2)(T_j(u) - T_j(-1)),  u = 2x/T - 1,

are its photon charge lambda_p plus what it exchanges with its 8 neighbours q,

    Q_pk - Q_p(k-1) = lambda_p + sum_q kappa_o(mid_pq, c_pq,k) m_pq,k (Qbar_q,k - Qbar_p,k)/S,

plus the overflow (below); o the orientation (row neighbours: h, column: v, diagonal: d),
mid_pq the pair's midpoint, c_pq,k = (Qbar_p,k + Qbar_q,k)/2/S its charge,
m_pq = (r_p + r_q)/2 (first-pass CRDS charges and rates, S = 1e4 DN). kappa_pq = kappa_qp: the exchange conserves charge.

    a_j(p)       = A_j + GP over (row, column),
    kappa_o(p, c) = sum_{n<=2} B_o,n c^n + GP over (row, column, charge),

and the overflow: near full well a fraction s(x) of the photon charge arriving in a pixel
(lambda of the previous pass; CRDS group 0 in the first) leaves it for the pixels within
SPILL_ROWS x SPILL_COLUMNS, g_(off, l) per offset and knot l of the piecewise-linear s(x) in
counts, s = sum_off g: what one pixel loses the others gain (linear, conserving; prior std
SPILL_PRIOR). GPs: squared-exponential kernels in the Hilbert-space approximation (Solin &
Sarkka 2020: sines on a padded box, weights with the kernel's spectral density as prior
variance). The model is linear in (A, B, GP weights, lambda); lambda_p is profiled out per pixel; the design
and its normal matrix do not depend on the hyperparameters (they scale the prior only).

Hyperparameters: coordinate search on the prediction of held-out pixels (one in five, out of
transit, segment 1; their ramps predicted from the coefficients of the others, only lambda
refitted). Then: fit segment 1, predict segment 4; fit all out of transit, lambda in transit
-> per-bin depths of the column sums (rows 10-20) minus SOSS (wasp39_charge_sharing_bins.py).
Data: median ramps of wasp39_joint_fit.py's cube (mean and joint fits agreed there).
  python wasp39_gp_charge_model.py <cube.npy> <out prefix> [passes (3)] [all|kept groups]
      [overflow knots, DN, comma separated]
writes <out prefix>_pass<n>.{json,npz}. Passes after the first drive the overflow with the
photon rates lambda of the previous pass; 'kept' fits only the groups of wasp39_truncation.py
(comparison).
"""
import sys, json, time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
import scipy.sparse as sp
from astropy.io import fits

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1]/'validation/runs/wasp39'
CRDS = Path.home()/'crds_cache/references/jwst/nirspec'
ROW0, COL0 = 9, 40
cube = np.load(sys.argv[1], mmap_mode='r')
prefix = sys.argv[2]
nints, ngroups, nrows, ncols = cube.shape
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
# Hilbert-space boxes (centre, half width, number of sines): rows, columns, charge / S.
ROW_BOX, COL_BOX_A, COL_BOX_K, CHARGE_BOX = (6., 8.5, 16), (82.5, 95., 24), (82.5, 95., 12), \
    (3.25, 4., 8)
# Overflow: fraction of the arriving charge leaving a pixel, piecewise linear in its counts
# (knots, DN; 1 at the last knot and above), spread over offsets up to SPILL_ROWS/COLUMNS.
KNOTS = np.array([float(k) for k in sys.argv[5].split(',')] if len(sys.argv) > 5
                 else [45e3, 50e3, 53e3, 55e3, 57e3])
SPILL_ROWS, SPILL_COLUMNS, SPILL_PRIOR = 5, 10, 1.
SPILL = [(dy, dx) for dy in range(-SPILL_ROWS, SPILL_ROWS + 1)
         for dx in range(-SPILL_COLUMNS, SPILL_COLUMNS + 1) if (dy, dx) != (0, 0)]


def median_ramp(index):
    return np.concatenate([np.median(cube[index, :, :, c0:c0 + 40], axis=0)
                           for c0 in range(0, ncols, 40)], axis=-1).astype(float)


t0 = time.time()
states = {s: median_ramp(i) for s, i in SAMPLES.items()}
crds = {s: sum(lin[k]*x**k for k in range(len(lin))) for s, x in states.items()}
print(f'median ramps {time.time() - t0:.0f} s', flush=True)
TOP = 1.02*states['out'][:, 1:-1, 1:-1].max()
interior = np.zeros((ngroups, nrows, ncols), bool)
interior[:, 1:-1, 1:-1] = True
GROUPS = sys.argv[4] if len(sys.argv) > 4 else 'all'   # 'kept': only those of trunc_groups
if GROUPS == 'kept':
    interior &= np.arange(ngroups)[:, None, None] < kept
eq_k, eq_r, eq_c = np.nonzero(interior)
n_eq = len(eq_k)
pixels, eq_local = np.unique(eq_r*ncols + eq_c, return_inverse=True)
n_pix = len(pixels)


def sines(z, box):
    centre, half, n = box
    m = np.arange(1, n + 1)
    return (np.sin(np.pi*m*(np.asarray(z, float)[..., None] - centre + half)/(2*half))
            / np.sqrt(half), np.pi*m/(2*half))


def position_basis(r, c, col_box):
    fr, _ = sines(r, ROW_BOX)
    fc, _ = sines(c, col_box)
    return (fr[..., :, None]*fc[..., None, :]).reshape(fr.shape[:-1] + (-1,))


def poly(x, j):
    u = np.clip(2*x/TOP - 1, -1, 1)
    return TOP/2*(np.cos(j*np.arccos(u)) - (-1.)**j)


N_A = ROW_BOX[2]*COL_BOX_A[2]
N_K = ROW_BOX[2]*COL_BOX_K[2]*CHARGE_BOX[2]
N_FIXED = 3 + 3*3
BLOCKS = {'fixed': slice(0, N_FIXED)}
for i, j in enumerate((2, 3, 4)):
    BLOCKS[f'a{j}'] = slice(N_FIXED + i*N_A, N_FIXED + (i + 1)*N_A)
for i, o in enumerate(ORIENTATIONS):
    BLOCKS[f'kappa {o}'] = slice(N_FIXED + 3*N_A + i*N_K, N_FIXED + 3*N_A + (i + 1)*N_K)
N_O = len(SPILL)*len(KNOTS)
BLOCKS['overflow'] = slice(N_FIXED + 3*N_A + 3*N_K, N_FIXED + 3*N_A + 3*N_K + N_O)
N_PAR = N_FIXED + 3*N_A + 3*N_K + N_O
FIXED_NAMES = [f'A{j}' for j in (2, 3, 4)] + [f'B {o} c^{n}' for o in ORIENTATIONS
                                              for n in range(3)]


def build(state):
    """Whitened design with lambda profiled out, whitened target, weights, raw A and y."""
    x, q = states[state], crds[state]
    zero = np.zeros((1,) + x.shape[1:])
    xz, qz = np.concatenate([zero, x]), np.concatenate([zero, q])
    pick = lambda a: a[eq_k, eq_r, eq_c]
    y = pick(np.diff(xz, axis=0))
    rate, mean_q = np.diff(qz, axis=0), (qz[1:] + qz[:-1])/2
    reference = np.maximum(np.abs(rate), np.abs(rate[:1]))  # floor: not ~0 once full
    w = 1/pick((2*READ**2 + np.maximum(rate, 0)/GAIN)/len(SAMPLES[state])
               + (FLOOR*reference)**2)
    A = np.zeros((n_eq, N_PAR))
    phi_p = position_basis(eq_r, eq_c, COL_BOX_A)
    for i, j in enumerate((2, 3, 4)):
        d = pick(-np.diff(poly(xz, j), axis=0))
        A[:, i] = d
        A[:, BLOCKS[f'a{j}']] = d[:, None]*phi_p
    for (dy, dx), o in OFFSETS:
        qr, qc = eq_r + dy, eq_c + dx
        m = (rate[eq_k, eq_r, eq_c] + rate[eq_k, qr, qc])/2
        exchange = m*(mean_q[eq_k, qr, qc] - mean_q[eq_k, eq_r, eq_c])/S
        c = (mean_q[eq_k, qr, qc] + mean_q[eq_k, eq_r, eq_c])/2/S
        for n in range(3):
            A[:, 3 + 3*o + n] += exchange*c**n
        phi = position_basis(eq_r + dy/2, eq_c + dx/2, COL_BOX_K)
        psi, _ = sines(c, CHARGE_BOX)
        A[:, BLOCKS[f'kappa {ORIENTATIONS[o]}']] += (exchange[:, None, None]*phi[:, :, None]
                                                     * psi[:, None, :]).reshape(n_eq, -1)
    # Overflow: g_(off, l) moves lambda_q B_l(xbar_q) from q to q + off (q loses it).
    arriving = RATES.get(state, q[0])          # photon charge per group (first: from reset)
    hats = overflow_basis((xz[1:] + xz[:-1])/2)
    leaving = np.pad(arriving[None, :, :, None]*hats, ((0, 0), (SPILL_ROWS, SPILL_ROWS),
                                                         (SPILL_COLUMNS, SPILL_COLUMNS),
                                                         (0, 0)))
    own = leaving[eq_k, eq_r + SPILL_ROWS, eq_c + SPILL_COLUMNS]
    base = BLOCKS['overflow'].start
    for i, (dy, dx) in enumerate(SPILL):
        source = leaving[eq_k, eq_r - dy + SPILL_ROWS, eq_c - dx + SPILL_COLUMNS]
        A[:, base + i*len(KNOTS):base + (i + 1)*len(KNOTS)] = source - own
    return A, y, w


def overflow_basis(x):
    """Piecewise-linear hats on KNOTS (0 below the first, the last one 1 above it)."""
    out = np.stack([np.interp(x, KNOTS, np.eye(len(KNOTS))[l]) for l in range(len(KNOTS))],
                   -1)
    out[..., -1] = np.where(x >= KNOTS[-1], 1., out[..., -1])
    out[..., 0] = np.where(x < KNOTS[0], 0., out[..., 0])
    return out


def profiled(A, y, w):
    """sqrt(w) (A - per-pixel weighted mean), same for y (lambda profiled out)."""
    total = np.bincount(eq_local, w)
    mean_A = sp.csr_matrix((w, (eq_local, np.arange(n_eq))), shape=(n_pix, n_eq)) @ A
    mean_y = np.bincount(eq_local, w*y)/total
    sw = np.sqrt(w)
    return sw[:, None]*(A - (mean_A/total[:, None])[eq_local]), sw*(y - mean_y[eq_local])


def spectral_scale(h):
    """sqrt of the prior variance of each parameter (fixed effects: 1, flat prior)."""
    scale = np.ones(N_PAR)
    _, wr = sines(0., ROW_BOX)
    for j in (2, 3, 4):
        _, wc = sines(0., COL_BOX_A)
        lr, lc, sigma = h['a rows'], h['a columns'], h[f'a{j} sigma']
        s = sigma**2*2*np.pi*lr*lc*np.exp(-0.5*((lr*wr[:, None])**2 + (lc*wc[None, :])**2))
        scale[BLOCKS[f'a{j}']] = np.sqrt(s.ravel())
    _, wc = sines(0., COL_BOX_K)
    _, wq = sines(0., CHARGE_BOX)
    lr, lc, lq, sigma = h['k rows'], h['k columns'], h['k charge'], h['k sigma']
    s = sigma**2*(2*np.pi)**1.5*lr*lc*lq*np.exp(
        -0.5*((lr*wr[:, None, None])**2 + (lc*wc[None, :, None])**2 + (lq*wq[None, None])**2))
    for o in ORIENTATIONS:
        scale[BLOCKS[f'kappa {o}']] = np.sqrt(s.ravel())
    if h.get('no overflow'):
        scale[BLOCKS['overflow']] = 0.
    if h.get('no kappa'):
        scale[3:N_FIXED] = 0.
        for o in ORIENTATIONS:
            scale[BLOCKS[f'kappa {o}']] = 0.
    return scale


def solve(normal, vector, h):
    scale = spectral_scale(h)
    precision = np.ones(N_PAR)
    precision[:N_FIXED] = 1e-10
    precision[BLOCKS['overflow']] = 1/SPILL_PRIOR**2
    matrix = scale[:, None]*normal*scale[None, :] + np.diag(precision)
    z = cho_solve(cho_factor(matrix), scale*vector)
    return scale*z


def chi2_by_pixel(A, y, w, theta):
    r = y - A @ theta
    lam = np.bincount(eq_local, w*r)/np.bincount(eq_local, w)
    res = r - lam[eq_local]
    return np.bincount(eq_local, w*res**2), lam, res*np.sqrt(w)


def fields(theta):
    """a_j per pixel, and kappa_o per pixel at a few charges, on the cube grid."""
    rr, cc = np.meshgrid(np.arange(nrows), np.arange(ncols), indexing='ij')
    phi = position_basis(rr, cc, COL_BOX_A)
    out = {f'a{j}': theta[i] + phi @ theta[BLOCKS[f'a{j}']] for i, j in enumerate((2, 3, 4))}
    phik = position_basis(rr, cc, COL_BOX_K)
    for i, o in enumerate(ORIENTATIONS):
        weights = theta[BLOCKS[f'kappa {o}']].reshape(-1, CHARGE_BOX[2])
        for c in CHARGES:
            psi, _ = sines(c, CHARGE_BOX)
            out[f'kappa {o} c={c}'] = (sum(theta[3 + 3*i + n]*c**n for n in range(3))
                                       + phik @ (weights @ psi))
    return out


CHARGES = (0.1, 0.5, 1., 2., 3., 4., 5., 5.5)
PASSES = int(sys.argv[3]) if len(sys.argv) > 3 else 3
RATES = {}  # per state: photon charge per group per pixel for the overflow (absent: CRDS q0)
MAIN = 'GP non-linearity + GP charge migration + overflow'
print(f'{n_eq} equations (groups: {GROUPS}), {n_pix} pixels, {N_PAR} parameters; '
      f'TOP {TOP:.0f}', flush=True)


def run_pass(n_pass):
    """Search, model comparison and depths; returns lambda maps (main model) per state."""
    global results
    results = {'TOP': TOP, 'equations': n_eq, 'pixels': n_pix, 'parameters': N_PAR,
               'rates': 'CRDS first pass' if n_pass == 1 else f'lambda of pass {n_pass - 1}'}
    lambdas = {}
    # 1. Hyperparameters from held-out pixels (segment 1).
    rng = np.random.default_rng(1)
    test_pixel = rng.random(n_pix) < 0.2
    test_eq = test_pixel[eq_local]
    A1, y1, w1 = build('seg1')
    P, py = profiled(A1, y1, w1)
    normal_all, vector_all = P.T @ P, P.T @ py
    normal_train = normal_all - P[test_eq].T @ P[test_eq]
    vector_train = vector_all - P[test_eq].T @ py[test_eq]
    del P, py
    print(f'segment 1 design and normal matrices {time.time() - t0:.0f} s', flush=True)
    dof_test = np.sum(np.bincount(eq_local)[test_pixel] - 1)


    def held_out(h):
        theta = solve(normal_train, vector_train, h)
        chi2, _, _ = chi2_by_pixel(A1, y1, w1, theta)
        return chi2[test_pixel].sum()/dof_test


    h = {'a rows': 1., 'a columns': 20., 'a2 sigma': 0.01, 'a3 sigma': 0.003, 'a4 sigma': 0.001,
         'k rows': 1., 'k columns': 20., 'k charge': 1., 'k sigma': 0.03}
    GRID = {'a rows': (0.5, 1., 2., 4.), 'a columns': (5., 10., 20., 40.),
            'a2 sigma': (0.001, 0.003, 0.01, 0.03, 0.1),
            'a3 sigma': (0.0003, 0.001, 0.003, 0.01, 0.03),
            'a4 sigma': (0.0001, 0.0003, 0.001, 0.003, 0.01), 'k rows': (0.5, 1., 2., 4.),
            'k columns': (5., 10., 20., 40.), 'k charge': (0.3, 0.6, 1., 2.),
            'k sigma': (0.003, 0.01, 0.03, 0.1, 0.3)}
    best = held_out(h)
    search = [dict(h, value=best)]
    for sweep in range(2):
        for key, values in GRID.items():
            for v in values:
                trial = dict(h, **{key: v})
                value = held_out(trial)
                search.append(dict(trial, value=value))
                if value < best:
                    best, h = value, trial
        print(f'sweep {sweep + 1}: held-out chi2/dof {best:.2f} with {h} '
              f'({time.time() - t0:.0f} s)',
              flush=True)
    results['hyperparameters'] = h
    results['search'] = search

    # 2. Models compared (held-out pixels, fit of segment 1, segment 4 predicted).
    MODELS = {MAIN: h,
              'GP non-linearity + GP charge migration, no overflow':
                  dict(h, **{'no overflow': True}),
              'GP non-linearity + overflow, no charge migration': dict(h, **{'no kappa': True}),
              'GP non-linearity, no charge migration or overflow':
                  dict(h, **{'no kappa': True, 'no overflow': True}),
              'shared non-linearity + kappa_o(c) polynomial':
                  dict(h, **{'a2 sigma': 0., 'a3 sigma': 0., 'a4 sigma': 0., 'k sigma': 0.,
                             'no overflow': True}),
              'shared non-linearity + kappa_o(c) polynomial + overflow':
                  dict(h, **{'a2 sigma': 0., 'a3 sigma': 0., 'a4 sigma': 0., 'k sigma': 0.})}
    A4, y4, w4 = build('seg4')
    k_pix = np.bincount(eq_local)
    region = {'kept 5': kept.ravel()[pixels] == 5,
              'kept < 5 (cut before)': kept.ravel()[pixels] < 5}
    for name, hm in MODELS.items():
        out = dict(held_out_chi2_dof=held_out(hm))
        theta = solve(normal_all, vector_all, hm)
        chi2, _, _ = chi2_by_pixel(A1, y1, w1, theta)
        out['fit_seg1_chi2_dof'] = float(chi2.sum()/np.sum(k_pix - 1))
        chi2, _, _ = chi2_by_pixel(A4, y4, w4, theta)
        out['seg4_from_seg1_chi2_dof'] = {k: float(chi2[m].sum()/np.sum(k_pix[m] - 1))
                                          for k, m in region.items()}
        out['seg4_from_seg1_chi2_dof']['all'] = float(chi2.sum()/np.sum(k_pix - 1))
        results[name] = out
        if name == MAIN:
            lambdas['seg1'] = chi2_by_pixel(A1, y1, w1, theta)[1]
            lambdas['seg4'] = chi2_by_pixel(A4, y4, w4, theta)[1]
        print(f'{name:48s} held-out {out["held_out_chi2_dof"]:9.1f}; fit seg1 '
              f'{out["fit_seg1_chi2_dof"]:9.1f}; seg4 from seg1 '
              + ', '.join(f'{k} {v:.1f}' for k, v in out['seg4_from_seg1_chi2_dof'].items()),
              flush=True)
    del A1, y1, w1, A4, y4, w4, normal_train, normal_all

    # 3. All out of transit: coefficients, residuals; lambda in transit; depths.
    A, y, w = build('out')
    P, py = profiled(A, y, w)
    normal_out, vector_out = P.T @ P, P.T @ py
    del P, py
    Ai, yi, wi = build('in')
    spec = np.load(RUNS/'prism/spec_trunccrds_seg001.npz')
    wl = np.full(ncols, np.nan)
    for c in range(ncols):
        i = np.nonzero(spec['x'] == c + COL0)[0]
        if len(i):
            wl[c] = spec['wavelengths'][i[0]]
    soss = {o: np.load(RUNS/f'soss/spectrum_self_ld_order{o}.npz') for o in (1, 2)}
    soss_depth = {round(e, 2): d for o in (2, 1) for e, d in zip(soss[o]['edges'][:-1],
                                                                 soss[o]['depth'])}


    def bins(li, lo):
        out = {}
        for lo_b, hi_b in ((0.86, 1.70), (1.70, 2.06)):
            diffs = []
            for e in np.round(np.arange(0.60, 2.0801, 0.04), 2):
                if (e < lo_b - 1e-9 or e >= hi_b - 1e-9
                        or not np.isfinite(soss_depth.get(e, np.nan))):
                    continue
                m = (wl >= e) & (wl < e + 0.04)
                if m.any():
                    diffs.append(1e6*((1 - li[m].sum()/lo[m].sum()) - soss_depth[e]))
            d = np.array(diffs)
            out[f'{lo_b}-{hi_b}'] = dict(n=len(d), mean=float(d.mean()), rms=float(d.std()))
        return out


    def columns(lam):
        full = np.zeros(nrows*ncols)
        full[pixels] = lam
        return full.reshape(nrows, ncols)[1:12].sum(0)


    def crds_columns(state, cut):
        """Reference: CRDS-corrected rates (least squares in time over the groups used)."""
        g = crds[state]
        r = np.zeros(g.shape[1:])
        for kk in range(2, ngroups + 1):
            t = np.arange(kk) - (kk - 1)/2
            r = np.where((kept if cut else ngroups) == kk,
                         np.tensordot(t, g[:kk], axes=(0, 0))/np.sum(t**2), r)
        return r[1:12].sum(0)


    depths = {'CRDS, groups cut (wasp39_truncation.py)': bins(crds_columns('in', True),
                                                              crds_columns('out', True)),
              'CRDS, all groups': bins(crds_columns('in', False), crds_columns('out', False))}
    arrays = dict(kept=kept, charge_last=crds['out'][-1], TOP=TOP, charges=np.array(CHARGES),
                  wavelength=wl)
    for name, hm in MODELS.items():
        theta = solve(normal_out, vector_out, hm)
        chi2, lam_out, res = chi2_by_pixel(A, y, w, theta)
        _, lam_in, _ = chi2_by_pixel(Ai, yi, wi, theta)
        li, lo = columns(lam_in), columns(lam_out)
        depths[name] = bins(li, lo)
        results[name]['fit_out_chi2_dof'] = float(chi2.sum()/np.sum(k_pix - 1))
        results[name]['fixed_out'] = dict(zip(FIXED_NAMES, theta[:N_FIXED].tolist()))
        g = theta[BLOCKS['overflow']].reshape(len(SPILL), len(KNOTS))
        results[name]['overflow_leaving_fraction'] = dict(zip(KNOTS.tolist(),
                                                              g.sum(0).tolist()))
        kernel = np.zeros((2*SPILL_ROWS + 1, 2*SPILL_COLUMNS + 1, len(KNOTS)))
        for (dy, dx), v in zip(SPILL, g):
            kernel[dy + SPILL_ROWS, dx + SPILL_COLUMNS] = v
        arrays[f'{name.replace(" ", "_")}|overflow_kernel'] = kernel
        tag = name.replace(' ', '_')
        arrays[f'{tag}|lambda_in_columns'], arrays[f'{tag}|lambda_out_columns'] = li, lo
        full = np.full((ngroups, nrows, ncols), np.nan)
        full[eq_k, eq_r, eq_c] = res
        arrays[f'{tag}|normalised_residuals'] = full
        for k, v in fields(theta).items():
            arrays[f'{tag}|{k}'] = v
        if name == MAIN:
            lambdas['out'], lambdas['in'] = lam_out, lam_in
    results['bins_minus_soss'] = depths
    print('\nper 0.04 um bin, depth - SOSS (ppm): mean, rms')
    for name, d in depths.items():
        print(f'  {name:48s} ' + '; '.join(f'{k}: {v["mean"]:+6.0f} {v["rms"]:5.0f} (n {v["n"]})'
                                           for k, v in d.items()))
    for name in MODELS:
        print(f'{name}: fit all out of transit chi2/dof {results[name]["fit_out_chi2_dof"]:.1f}; '
              + ', '.join(f'{k} {v:.4f}' for k, v in results[name]['fixed_out'].items())
              + '; leaving fraction at knots (kDN) '
              + ', '.join(f'{k/1e3:.0f}: {v:.3f}'
                          for k, v in results[name]['overflow_leaving_fraction'].items()))
    with open(prefix + f'_pass{n_pass}.json', 'w') as f:
        json.dump(results, f, indent=1, default=float)
    np.savez_compressed(prefix + f'_pass{n_pass}.npz', **arrays)
    return lambdas


for n_pass in range(1, PASSES + 1):
    print(f'\n=== pass {n_pass} ===', flush=True)
    lambdas = run_pass(n_pass)
    for state, lam in lambdas.items():  # the photon rates drive the exchange of the next pass
        full = np.diff(np.concatenate([np.zeros((1, nrows, ncols)), crds[state]])[:2],
                       axis=0)[0].ravel()
        full[pixels] = lam
        RATES[state] = full.reshape(nrows, ncols)
