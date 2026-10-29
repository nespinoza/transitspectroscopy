"""Non-linearity + brighter-fatter exchange + blooming, with physical constraints (prototype).

All groups of every pixel are used. The increments of pixel p (counts x above bias, Q = g_p(x),
g_p(0) = 0 at the reset one group before group 0) are

    dQ_pk = lambda_p (1 - s_pk)                                     own photon charge collected
            + sum_q kappa_o(mid_pq, c_pq,k) m_pq,k (Qbar_q,k - Qbar_p,k)/S   brighter-fatter
            + sum_off c_off lambda_(p-off) s_(p-off),k                 blooming from p - off

with g_p and kappa_o the Gaussian-process fields of wasp39_gp_charge_model.py (hyperparameters
from its search, fixed here). The blooming follows Zengilowski et al. (2021, JATIS 7, 026002):
a pixel at full well stops collecting, and a share of its photocurrent (> 60% there) is
collected by its neighbours. Hence

- s_pk in [0, 1], the fraction of the photon charge arriving in interval k that p does not
  keep. 'knots': s = sum_l sigma_l B_l(u), u = xbar_pk - F_p (interval mean counts minus the
  pixel's own full well F_p, the plateau of its out-of-transit ramp; the median elsewhere),
  B_l ramps between knots, sigma_l >= 0, sum sigma_l = 1: monotonic, 0 well below full well,
  1 once full. 'fill': s = the fraction of the interval the pixel spends full, from the counts
  at its start and its rate before filling (no parameters).
- c_off >= 0, the share collected by the pixel at offset off (up to 5 rows x 10 columns),
  sum_off c_off = eta <= 1 (the rest is lost, e.g. recombined).

lambda_p is profiled out with its column (1 - s_pk). The incoming term uses lambda of the
previous iteration. Alternating: (A) given s, the GP weights and c (bounded QP, the GP part
solved analytically: Schur complement); (B) given c, the GP weights and sigma ('knots'); and
lambda is updated. Tests as wasp39_gp_charge_model.py: fit segment 1 out of transit, predict
segment 4 (lambda refitted, with its own incoming charge); fit all out of transit, lambda in
transit, per-bin depths of the column sums (rows 10-20) minus SOSS.
  python wasp39_blooming_model.py <cube.npy> <gp model json (hyperparameters)> <out prefix>
      [iterations (6)]
"""
import sys, json, time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
import scipy.sparse as sp
from astropy.io import fits

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1]/'validation/runs/wasp39'
CRDS = Path.home()/'crds_cache/references/jwst/nirspec'
ROW0, COL0 = 9, 40
cube = np.load(sys.argv[1], mmap_mode='r')
H = json.load(open(sys.argv[2]))['hyperparameters']
prefix = sys.argv[3]
ITERATIONS = int(sys.argv[4]) if len(sys.argv) > 4 else 6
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
ROW_BOX, COL_BOX_A, COL_BOX_K, CHARGE_BOX = (6., 8.5, 16), (82.5, 95., 24), (82.5, 95., 12), \
    (3.25, 4., 8)
U_KNOTS = np.array([-8000., -4000., -2000., -1000., -400., 0.])  # counts minus full well
SPILL_ROWS, SPILL_COLUMNS = 5, 10
SPILL = [(dy, dx) for dy in range(-SPILL_ROWS, SPILL_ROWS + 1)
         for dx in range(-SPILL_COLUMNS, SPILL_COLUMNS + 1) if (dy, dx) != (0, 0)]
FULL_TOLERANCE = 300.


def median_ramp(index):
    return np.concatenate([np.median(cube[index, :, :, c0:c0 + 40], axis=0)
                           for c0 in range(0, ncols, 40)], axis=-1).astype(float)


t0 = time.time()
states = {s: median_ramp(i) for s, i in SAMPLES.items()}
crds = {s: sum(lin[k]*x**k for k in range(len(lin))) for s, x in states.items()}
TOP = 1.02*states['out'][:, 1:-1, 1:-1].max()
interior = np.zeros((ngroups, nrows, ncols), bool)
interior[:, 1:-1, 1:-1] = True
eq_k, eq_r, eq_c = np.nonzero(interior)
n_eq = len(eq_k)
pixels, eq_local = np.unique(eq_r*ncols + eq_c, return_inverse=True)
n_pix = len(pixels)
# Full well per pixel: the plateau of the out-of-transit ramp (median of those elsewhere).
_x = states['out']
_increments = np.diff(np.concatenate([np.zeros((1, nrows, ncols)), _x]), axis=0)
plateau = (_increments[-1] < 0.2*_increments[0]) & (_x[-1] > 45e3)
FULL = np.full((nrows, ncols), np.median(_x[-1][plateau]))
FULL[plateau] = _x[-1][plateau]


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
BLOCKS = {}
for i, j in enumerate((2, 3, 4)):
    BLOCKS[f'a{j}'] = slice(N_FIXED + i*N_A, N_FIXED + (i + 1)*N_A)
for i, o in enumerate(ORIENTATIONS):
    BLOCKS[f'kappa {o}'] = slice(N_FIXED + 3*N_A + i*N_K, N_FIXED + 3*N_A + (i + 1)*N_K)
N_GP = N_FIXED + 3*N_A + 3*N_K


def build_gp(state):
    """Design of the non-linearity and exchange (n_eq x N_GP), target and weights."""
    x, q = states[state], crds[state]
    zero = np.zeros((1,) + x.shape[1:])
    xz, qz = np.concatenate([zero, x]), np.concatenate([zero, q])
    pick = lambda a: a[eq_k, eq_r, eq_c]
    y = pick(np.diff(xz, axis=0))
    rate, mean_q = np.diff(qz, axis=0), (qz[1:] + qz[:-1])/2
    reference = np.maximum(np.abs(rate), np.abs(rate[:1]))
    w = 1/pick((2*READ**2 + np.maximum(rate, 0)/GAIN)/len(SAMPLES[state])
               + (FLOOR*reference)**2)
    A = np.zeros((n_eq, N_GP))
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
    return A, y, w


def spectral_scale(h):
    scale = np.ones(N_GP)
    _, wr = sines(0., ROW_BOX)
    _, wc = sines(0., COL_BOX_A)
    for j in (2, 3, 4):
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
    if h.get('no exchange'):
        scale[3:N_FIXED] = 0.
        for o in ORIENTATIONS:
            scale[BLOCKS[f'kappa {o}']] = 0.
    return scale


SCALE = spectral_scale(H)
PRECISION = np.ones(N_GP)
PRECISION[:N_FIXED] = 1e-10


def u_ramps(u):
    """B_l(u): 0 below knot l, 1 above knot l + 1, linear between (l = 0..len - 2)."""
    return np.stack([np.clip((u - U_KNOTS[l])/(U_KNOTS[l + 1] - U_KNOTS[l]), 0, 1)
                     for l in range(len(U_KNOTS) - 1)], -1)


def interval_state(state):
    """u (interval mean counts minus full well) and the fill fraction, (group, row, column)."""
    x = states[state]
    xz = np.concatenate([np.zeros((1, nrows, ncols)), x])
    u = (xz[1:] + xz[:-1])/2 - FULL
    increments = np.diff(xz, axis=0)
    # Rate before filling: the largest increment among the intervals not yet near full well.
    below = xz[1:] < FULL - FULL_TOLERANCE
    rate = np.maximum.accumulate(np.where(below, increments, 0.), axis=0)
    rate = np.where(rate > 0, rate, np.maximum(increments[0], 1.))
    rate = np.concatenate([rate[:1], rate[:-1]])          # known at the interval's start
    fill = np.where(xz[1:] < FULL - FULL_TOLERANCE, 0.,
                    np.clip(1 - (FULL - xz[:-1])/rate, 0., 1.))
    fill = np.where(xz[:-1] >= FULL - FULL_TOLERANCE, 1., fill)
    return u, fill


def s_map(state, mode, sigma):
    u, fill = interval_state(state)
    return fill if mode == 'fill' else u_ramps(u) @ sigma


def incoming_columns(lam_map, values):
    """For each offset: lambda_(p-off) values_(p-off),k at the equations, (n_eq, n_offsets)."""
    source = np.pad(lam_map[None]*values, ((0, 0), (SPILL_ROWS, SPILL_ROWS),
                                           (SPILL_COLUMNS, SPILL_COLUMNS)))
    return np.stack([source[eq_k, eq_r - dy + SPILL_ROWS, eq_c - dx + SPILL_COLUMNS]
                     for dy, dx in SPILL], -1)


def project(M, y, w, local):
    """sqrt(w) (M - local * per-pixel weighted fit on local), and the same for y."""
    lw = w*local
    norm = np.bincount(eq_local, lw*local)
    norm = np.where(norm > 0, norm, 1.)
    sw = np.sqrt(w)
    yp = sw*(y - local*(np.bincount(eq_local, lw*y)/norm)[eq_local])
    if M is None:
        return None, yp
    coef = sp.csr_matrix((lw, (eq_local, np.arange(n_eq))), shape=(n_pix, n_eq)) @ M
    return sw[:, None]*(M - local[:, None]*(coef/norm[:, None])[eq_local]), yp


class GPNormal:
    """The GP block of the normal equations for a given local column (cached)."""

    def __init__(self, A, w, local):
        Ap, _ = project(A, np.zeros(n_eq), w, local)
        Ap *= SCALE[None, :]
        self.Ap = Ap
        self.factor = cho_factor(Ap.T @ Ap + np.diag(PRECISION))


def solve_constrained(gpn, C, yp, kind):
    """min |yp - Ap z - C c|^2 + |z|^2_prior over z (analytic) and c (constrained):
    kind 'spill': c >= 0, sum c <= 1; 'sigma': c >= 0, sum c = 1; 'none': no C."""
    bg = gpn.Ap.T @ yp
    xg = cho_solve(gpn.factor, bg)
    if kind == 'none':
        return SCALE*xg, np.zeros(0)
    Ngc = gpn.Ap.T @ C
    X = cho_solve(gpn.factor, Ngc)
    Hm = C.T @ C - Ngc.T @ X
    f = C.T @ yp - Ngc.T @ xg
    norm = np.max(np.abs(np.diag(Hm)))
    Hn, fn = Hm/norm, f/norm
    n = C.shape[1]
    if kind == 'spill':
        constraints = [dict(type='ineq', fun=lambda c: 1 - c.sum(), jac=lambda c: -np.ones(n))]
        start = np.full(n, 0.5/n)
    else:
        constraints = [dict(type='eq', fun=lambda c: c.sum() - 1, jac=lambda c: np.ones(n))]
        start = np.full(n, 1./n)
    result = minimize(lambda c: 0.5*c @ Hn @ c - fn @ c, start, jac=lambda c: Hn @ c - fn,
                      bounds=[(0, None)]*n, constraints=constraints, method='SLSQP',
                      options=dict(maxiter=500, ftol=1e-12))
    c = np.clip(result.x, 0, None)
    return SCALE*(xg - X @ c), c


def residuals(A, y, w, theta, spill, s, lam_map, iterations=1):
    """lambda (profiled with 1 - s), chi2 per pixel and normalised residuals; the incoming
    charge uses lam_map, updated `iterations` times with the lambda found."""
    local = 1 - s[eq_k, eq_r, eq_c]
    for _ in range(iterations):
        r = y - A @ theta
        if len(spill):
            r = r - incoming_columns(lam_map, s) @ spill
        norm = np.bincount(eq_local, w*local*local)
        lam = np.bincount(eq_local, w*local*r)/np.where(norm > 0, norm, 1.)
        lam_map = full_lambda_from(lam_map, lam)
    res = r - local*lam[eq_local]
    return lam, np.bincount(eq_local, w*res**2), res*np.sqrt(w), lam_map


def full_lambda_from(previous, lam):
    out = previous.ravel().copy()
    out[pixels] = lam
    return out.reshape(nrows, ncols)


def fit(state, mode):
    """Alternating fit. mode: 'none' (no blooming), 'fill' or 'knots'."""
    A, y, w = build_gp(state)
    lam_map = crds[state][0].copy()
    sigma = np.diff(np.r_[0., np.interp(U_KNOTS[1:], [-2000., 0.], [0., 1.])])  # start
    spill = np.zeros(len(SPILL))
    s = np.zeros((ngroups, nrows, ncols)) if mode == 'none' else s_map(state, mode, sigma)
    history = []
    gp_one = gpn = None
    for it in range(1 if mode == 'none' else ITERATIONS):
        # (A) GP weights and spill shares given s (lambda profiled with 1 - s).
        local = 1 - s[eq_k, eq_r, eq_c]
        if gpn is None or mode == 'knots':  # s changes only in 'knots'
            gpn = None
            gpn = GPNormal(A, w, local)
        C = None if mode == 'none' else incoming_columns(lam_map, s)
        Cp, yp = project(C, y, w, local)
        theta, spill_new = solve_constrained(gpn, Cp, yp, 'none' if mode == 'none' else 'spill')
        if mode != 'none':
            spill = spill_new
        lam, chi2, _, lam_map = residuals(A, y, w, theta, spill, s, lam_map)
        history.append(dict(iteration=it, step='A', chi2_dof=float(chi2.sum()/(n_eq - n_pix)),
                            eta=float(spill.sum()), sigma=sigma.tolist()))
        print(f'  {state} {mode} it {it} A: chi2/dof {history[-1]["chi2_dof"]:.1f}, eta '
              f'{spill.sum():.3f} ({time.time() - t0:.0f} s)', flush=True)
        if mode != 'knots':
            continue
        # (B) GP weights and sigma given the spill shares (lambda of step A in both terms).
        u, _ = interval_state(state)
        ramps = u_ramps(u)                                      # (g, r, c, l)
        own = (lam_map[None, :, :, None]*ramps)[eq_k, eq_r, eq_c]
        incoming = np.stack([incoming_columns(lam_map, ramps[..., l]) @ spill
                             for l in range(ramps.shape[-1])], -1)
        if gp_one is None:
            gp_one = GPNormal(A, w, np.ones(n_eq))
        Cp, yp = project(incoming - own, y, w, np.ones(n_eq))
        theta, sigma = solve_constrained(gp_one, Cp, yp, 'sigma')
        s = s_map(state, mode, sigma)
        print(f'  {state} {mode} it {it} B: sigma {np.round(sigma, 3)}', flush=True)
    return dict(theta=theta, spill=spill, sigma=sigma, s=s, lam=lam, lam_map=lam_map,
                history=history)


def predict(state, mode, model, iterations=4):
    A, y, w = build_gp(state)
    s = np.zeros((ngroups, nrows, ncols)) if mode == 'none' else \
        s_map(state, mode, model['sigma'])
    lam, chi2, res, lam_map = residuals(A, y, w, model['theta'], model['spill'], s,
                                        crds[state][0].copy(), iterations)
    return lam, chi2, res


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
    return full_lambda_from(np.zeros((nrows, ncols)), lam)[1:12].sum(0)


print(f'{n_eq} equations, {n_pix} pixels, {N_GP} GP parameters, {len(SPILL)} spill shares; '
      f'full well: {plateau.sum()} plateaus, median {np.median(FULL[plateau]):.0f} DN',
      flush=True)
k_pix = np.bincount(eq_local)
region = {'kept 5': kept.ravel()[pixels] == 5, 'kept < 5': kept.ravel()[pixels] < 5}
results = dict(hyperparameters=H, full_well_median=float(np.median(FULL[plateau])),
               u_knots=U_KNOTS.tolist(), spill=SPILL)
arrays = dict(kept=kept, full=FULL, plateau=plateau, wavelength=wl)
for mode in ('none', 'fill', 'knots'):
    one = fit('seg1', mode)
    _, chi2, _ = predict('seg4', mode, one)
    test = {k: float(chi2[m].sum()/np.sum(k_pix[m] - 1)) for k, m in region.items()}
    test['all'] = float(chi2.sum()/np.sum(k_pix - 1))
    out = fit('out', mode)
    lam_in, _, _ = predict('in', mode, out)
    _, chi2_out, res_out = predict('out', mode, out, iterations=1)
    li, lo = columns(lam_in), columns(out['lam'])
    results[mode] = dict(seg4_from_seg1_chi2_dof=test, fit_seg1=one['history'],
                         fit_out=out['history'], eta_out=float(out['spill'].sum()),
                         sigma_out=out['sigma'].tolist(), bins_minus_soss=bins(li, lo))
    kernel = np.zeros((2*SPILL_ROWS + 1, 2*SPILL_COLUMNS + 1))
    for (dy, dx), v in zip(SPILL, out['spill']):
        kernel[dy + SPILL_ROWS, dx + SPILL_COLUMNS] = v
    full_res = np.full((ngroups, nrows, ncols), np.nan)
    full_res[eq_k, eq_r, eq_c] = res_out
    arrays.update({f'{mode}|kernel': kernel, f'{mode}|residuals': full_res,
                   f'{mode}|s_out': out['s'], f'{mode}|lambda_in_columns': li,
                   f'{mode}|lambda_out_columns': lo})
    b = results[mode]['bins_minus_soss']
    print(f'{mode:6s}: seg4 from seg1 chi2/dof ' + ', '.join(f'{k} {v:.1f}'
                                                         for k, v in test.items())
          + f'; eta {out["spill"].sum():.3f}; bins - SOSS rms {b["0.86-1.7"]["rms"]:.0f} / '
          f'{b["1.7-2.06"]["rms"]:.0f} (mean {b["0.86-1.7"]["mean"]:+.0f} / '
          f'{b["1.7-2.06"]["mean"]:+.0f})', flush=True)
    with open(prefix + '.json', 'w') as f:
        json.dump(results, f, indent=1, default=float)
    np.savez_compressed(prefix + '.npz', **arrays)
print(f'done {time.time() - t0:.0f} s')
