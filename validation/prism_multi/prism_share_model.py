"""Simple forward model of PRISM ramps fitted to out-of-transit data only: per-pixel sharing of
the photocurrent with the neighbours plus a fraction of it that is never recorded.

Picture: photo-electrons land in a pixel; while it has room it keeps most of them, hands a
small, charge-dependent fraction to its neighbours (stored charge pushes arriving electrons
away) and loses a fraction (not recorded). A full pixel is a wall: its stored charge repels
everything that reaches it, its own photocurrent and whatever its neighbours send, and hands
it to its own neighbours with the spill split. The spill of a cluster of full pixels thus
ends on the non-full pixels around the cluster (no charge is kept inside it). Every pixel
treats all charge arriving at it alike, whatever its origin (photons, sharing or spill).

For every pixel p of the region (compact ramps of prism_reduce_ramps.py; one ring of
neighbours, not in the likelihood) the recorded charge Q (DN) is integrated from the reset in
midpoint steps (at most STEP_DN per step for the brightest pixel). With A_p = lambda_p + I_p
all that arrives at p (I_p from neighbours):

  dQ_p/dt = (1 - s_p) A_p (1 - T_p)
  I_p = sum_off c_off,p-off A_p-off,   c_off,q = s_q spill_off + (1 - s_q) phi_off,q

(the steady state of the flow, solved exactly at every evaluation: a linear system over the
pixels of the window).
- refusal: a pixel accepts (1 - s_p) of what arrives. s_p = 0 below Q_on, 1 at and above the
  full well F_p, and in between a sigmoid-like Kumaraswamy curve of the fill
  x = (Q_p - Q_on)/(F_p - Q_on): s = 1 - (1 - x^a)^b (a, b >= 1; a = b = 1 is a straight
  ramp; a sets how gently refusal starts, b how slowly the last room closes). Q_on, a, b
  global; Q_on between Q_LO and F (prior broad; Goudfrooij et al. 2023 find NIRISS charge
  migration detectable from ~20-25 kADU). F_p = F + 600 e_p: one full well for all pixels,
  with a small per-pixel offset (prior e_p ~ N(0, 1); plateaus scatter by ~565 DN and repeat
  between datasets to ~60 DN).
- spill: what a pixel refuses goes to its neighbours, more to those with room: the share to
  p + off is w_off r_(p+off)/sum_off' w_off' r_(p+off') (1 - w_lost), r = 0.01 + (1 - s)
  (global split w: row - 1, row + 1, horizontal w_h/2 each, diagonal w_d/4 each; w_lost never
  recorded). In a fully saturated row the horizontal neighbours have no room, so refused
  charge goes across rows; at the end of a saturated stretch it can go along the row.
- sharing: phi_off,p = f_o,p/n_o of the accepted charge goes to each neighbour of orientation
  o (n_h = n_v = 2, n_d = 4), f_o,p = 1 - exp(-(b_o1,p u_p + b_o2,p u_p^2)) in [0, 1)
  (u = Q_p/U; ~ b_o1 u + b_o2 u^2 when small). A constant part is not identifiable (the
  lambda map absorbs it), so the fractions vanish at Q = 0.
- f_g,p = clip(g1 u + ... + gK u^K, 0, 1) (K = N_GHOST, 3 by default): the fraction never
  recorded ("ghost"), per pixel
  (initial: CRDS linearity, 1 - 1/crds'(Q)). For the mean ramps a lost fraction and a read-out
  non-linearity are the same thing (both give x(lambda t) of one pixel), so there is no
  separate read-out curve.
- T_p = f_h + f_v + f_d + f_g; where T_p > 1 all fractions are divided by T_p (nothing stays).
- recorded counts x = Q + b_dp (bias residual per pixel and dataset); group 0 lasts
  (1 + tau_d) group times.
Charge is conserved: only f_g, w_lost and the edge of the region remove it.
Data: median ramps of the out-of-transit blocks (OOT) of Kepler-51, TOI-3714, PH2 (two
exposures), WASP-39 b and HATS-72. Likelihood: increments of all groups (x_0 for group 0),
Gaussian with the empirical covariance of each pixel's increments over the blocks (variance and
lag-1 covariance of consecutive-block differences, 5-sigma clipped, times (pi/2)/blocks for the
median): read, photon, reset and jitter noise as measured, no floor.
Fit: Levenberg-Marquardt on the whitened residuals and the Gaussian priors (exact Jacobian,
forward mode; L-BFGS stalls on this steep, badly conditioned chi2).
After the fit: WASP-39 b in transit (flat bottom) with every detector parameter fixed, only
lambda and bias free per pixel; depth per bin = 1 - sum lambda_in/sum lambda_out.
  python prism_share_model.py <ramps dir> <out prefix> [iterations (60)] [first column]
      [last column + 1] [split directions switched off, e.g. h or h,d; - for none]
      [starting Q_on (22000); with a warm start, moves Q_on there; - keeps it]
      [warm start: _fit.npz / _ckpt.npz of a knee fit or of a linear-knee (16bb70a) fit; -]
      [room offset ROOM0 (0.01); 1e6 = spill blind to room, as in 16bb70a]
      [fixed Q_on in DN (profile of the onset); - for free]
      (subarray columns; default all)
"""
import sys, os, json, time, glob, itertools
from pathlib import Path
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prism_joint_model import ROWS, COLS, CRDS, RUNS                  # noqa: E402
from prism_forward_model import shift, depth_bins                     # noqa: E402

U, STEP_DN, CLIP, B0, F_REF, Q_LO, ROOM0 = 6e4, 625., 5., 0.01, 55400., 15000., 0.01
Q_ON_FIX = None                                         # knee onset held fixed (DN)
# refusal form: 'knee' (Kumaraswamy, Q_on, a, b) or 'exp' (s = exp(-(F_p - Q)/L), one length L)
REFUSAL = os.environ.get('PRISM_REFUSAL', 'knee')
# halo: a fraction eta of the lost spill lands on the other pixels with exp(-r) profile
HALO = os.environ.get('PRISM_HALO', '0') == '1'
HALO_L0, L0_EXP = 3., 1000.     # halo length scale (pixels), refusal length (DN) at zero
HALO_REACH = 40                                          # virtual columns beyond the window
DETECTOR = ('b_log', 'e_g', 'e_full', 'full_z', 'z_on', 'alpha', 'beta', 'bloom_logit', 'halo',
            'g_shape')
N_SUB_MAX = 100                                         # cap on RK2 steps per group
BLOOM0 = np.array([0.25, 0.25, 0.05, 0.05, 0.4])         # row - 1, row + 1, h, d, lost
SPLIT_NAMES = ('row-1', 'row+1', 'h', 'd')
SPLIT_ON = np.ones(5, bool)                               # directions allowed in the split
# directions (dy, dx), orientation (h 0, v 1, d 2), share per neighbour, spill index
DIRECTIONS = [((-1, 0), 1, 0.5, 0), ((1, 0), 1, 0.5, 1), ((0, -1), 0, 0.5, 2),
              ((0, 1), 0, 0.5, 2), ((-1, -1), 2, 0.25, 3), ((-1, 1), 2, 0.25, 3),
              ((1, -1), 2, 0.25, 3), ((1, 1), 2, 0.25, 3)]
# out-of-transit integrations (first_int of the blocks) per dataset: file pattern, ranges
OOT = {'kepler51': ('kepler51_04101', [(500, 4800), (10300, 10700)]),
       'toi3714': ('toi3714_04101', [(500, 5500), (11000, 16700)]),
       'ph2a': ('ph2_04101', [(500, 13000)]),
       'ph2b': ('ph2_04102', [(14800, 20000)]),
       'wasp39': ('wasp39_04101', [(500, 8200), (15900, 21500)]),
       'hats72': ('hats72_04101', [(500, 7400), (19400, 23600)])}
# training set added 2026-11-01 (prism_fetch_reduce.py): out of transit / eclipse
OOT_NEW = {'trappist1a': ('trappist1_1331o001_04101', [(500, 4700), (7500, 10497)]),
           'trappist1b': ('trappist1_1331o002_04101', [(500, 4500), (7000, 10497)]),
           'trappist1c': ('trappist1_1331o003_04101', [(500, 5000), (7800, 10497)]),
           'trappist1d': ('trappist1_1331o104_04101', [(500, 5300), (7900, 10497)]),
           'teegarden': ('teegarden_04101', [(500, 15000), (16800, 26365)]),
           'lp791': ('lp791_04101', [(500, 4500), (7300, 8175)]),
           'wasp103': ('wasp103_04102', [(500, 7500), (14800, 25791)]),
           'toi4010': ('toi4010_04102', [(500, 4600), (9600, 11583)]),
           'wd0145': ('wd0145_03101', [(60, 467)]),
           'toi3984': ('toi3984_04101', [(500, 7500), (14000, 18105)]),
           'kepler167': ('kepler167_04101', [(500, 22368)])}
# bright visits that sample WASP-39 b's high charges (survey; out-of-transit ranges from
# prism_white_lc.py): with PRISM_DATASETS=bright (all of the above plus these)
OOT_BRIGHT = {'wasp6': ('wasp6_04101', [(500, 7000), (15200, 19380)]),
              'wasp19a': ('wasp19a_04101', [(500, 5300), (10600, 13318)]),
              'wasp19b': ('wasp19b_04102', [(500, 8500), (13500, 18204)]),
              'toi4010b': ('toi4010b_04102', [(500, 5800), (14000, 16275)]),
              'toi4010c': ('toi4010c_04102', [(500, 6500), (16200, 19000)])}
IN_TRANSIT = ('wasp39_04101', [(11240, 14240)])          # flat bottom, for the depths only
DATASETS_BASE = tuple(OOT)
if os.environ.get('PRISM_DATASETS', 'base') in ('all', 'bright'):
    OOT.update(OOT_NEW)
if os.environ.get('PRISM_DATASETS', 'base') == 'bright':
    OOT.update(OOT_BRIGHT)
DATASETS = tuple(OOT)
N_GHOST = int(os.environ.get('PRISM_NGHOST', '3'))       # ghost (non-linearity) polynomial order
BARRIER, MAX_STEP = 1e3, 1.0      # barrier prior slope; largest parameter change per iteration
# ghost base: 'crds' (uniform-light limit, N_GHOST terms) or '3' (legacy 3-term base); scale of
# the per-pixel deviation from it (g = base + GHOST_SCALE e_g, e_g ~ N(0, 1))
GHOST_BASE = os.environ.get('PRISM_GHOST_BASE', '3')
GHOST_SCALE = float(os.environ.get('PRISM_GHOST_SCALE', '0.2'))
# global shape shift of the ghost base, PRISM_GSHAPE = number of shared correction terms (0: off):
# g_k = base_k s^k (base at s Q; s = exp(g_shape[0])) + GHOST_SCALE (g_shape[k] + e_g[k]); the
# per-pixel e_g perturb each pixel's coefficients around the shifted shape
G_SHAPE = int(os.environ.get('PRISM_GSHAPE', '0'))
# steeper sharing: PRISM_SHARE_POW = P > 0 adds b_o3 u^P to each sharing law (b gets a third
# term; prism_share_reduced.py fits it as global b_high); 0: off
SHARE_POW = int(os.environ.get('PRISM_SHARE_POW', '0'))
# held-out integrations: PRISM_SPLIT = 'train' or 'val' builds the median ramps from 70% or 30%
# of each dataset's blocks: the blocks (in time order) in 30 equal chunks, chunks 2, 5, 8 of
# every ten held out; '' (default): all blocks
SPLIT = os.environ.get('PRISM_SPLIT', '')


def load_state(directory, pattern, ranges):
    """Median ramp of the blocks in ranges (groups, rows, columns; region plus one ring), its
    empirical increment variance and lag-1 covariance (for the median), block count, mask."""
    files = sorted(f for f in glob.glob(f'{directory}/ramps_{pattern}_*.npz') if '.part' not in f)
    blocks, mask = [], []
    for f in files:
        a = np.load(f)
        r0, c0 = ROWS[0] - int(a['rows'][0]), COLS[0] - int(a['cols'][0])
        first, block = a['first_int'], int(a['block'])
        use = np.any([(first >= lo) & (first + block <= hi) for lo, hi in ranges], axis=0)
        if use.any():
            blocks.append(a['ramps'][use][:, :, r0 - 1:r0 + ROWS[1] - ROWS[0] + 1,
                                          c0 - 1:c0 + COLS[1] - COLS[0] + 1].astype(float))
        mask.append(a['mask_dq'][r0 - 1:r0 + ROWS[1] - ROWS[0] + 1,
                                 c0 - 1:c0 + COLS[1] - COLS[0] + 1] != 0)
    blocks = np.concatenate(blocks)
    if SPLIT:
        held = np.isin(np.arange(len(blocks))*30//len(blocks) % 10, (2, 5, 8))
        blocks = blocks[held if SPLIT == 'val' else ~held]
    d = np.diff(np.concatenate([np.zeros((len(blocks), 1) + blocks.shape[2:]), blocks], 1), axis=1)
    pair = (d[1:] - d[:-1])/np.sqrt(2)                       # consecutive blocks: no trends
    med = np.median(pair, axis=0)
    mad = 1.4826*np.median(np.abs(pair - med), axis=0)
    good = np.abs(pair - med) < CLIP*np.maximum(mad, 1e-3)
    n = good.sum(0)
    var = np.where(good, pair**2, 0).sum(0)/n
    g2 = good[:, 1:] & good[:, :-1]
    cov = np.where(g2, pair[:, 1:]*pair[:, :-1], 0).sum(0)/g2.sum(0)
    m = len(blocks)
    return dict(x=np.median(blocks, axis=0), var=var*np.pi/2/m, cov=cov*np.pi/2/m, blocks=m,
                mask=np.any(mask, axis=0))


def whitening(var, cov):
    """Per pixel inverse Cholesky factor of the tridiagonal covariance of the increments,
    (rows, columns, groups, groups); lag-1 correlations clipped to +-0.45 (positive definite)."""
    g = var.shape[0]
    rho = np.clip(cov/np.sqrt(var[1:]*var[:-1]), -0.45, 0.45)
    C = np.zeros(var.shape[1:] + (g, g))
    for k in range(g):
        C[..., k, k] = var[k]
    for k in range(g - 1):
        C[..., k, k + 1] = C[..., k + 1, k] = rho[k]*np.sqrt(var[k]*var[k + 1])
    return np.linalg.inv(np.linalg.cholesky(C))


def prepare(directory, col_range=None):
    states = {t: load_state(directory, p, r) for t, (p, r) in OOT.items()}
    states['wasp39_in'] = load_state(directory, *IN_TRANSIT)
    c0 = COLS[0] - 1
    if col_range is not None:                      # crop, keeping one ring column each side
        j0, j1 = col_range[0] - 1 - c0, col_range[1] + 1 - c0
        for s in states.values():
            for k in ('x', 'var', 'cov'):
                s[k] = s[k][..., j0:j1]
            s['mask'] = s['mask'][:, j0:j1]
        c0 = col_range[0] - 1
    nr, nc = states['kepler51']['x'].shape[1:]
    x_k = states['kepler51']['x']
    bad = np.any([s['mask'] for s in states.values()], axis=0) | (np.abs(2*x_k[0] - x_k[1]) > 500)
    interior = np.zeros((nr, nc), bool)
    interior[1:-1, 1:-1] = True
    near_bad = np.zeros_like(bad)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            near_bad |= np.roll(np.roll(bad, dy, 0), dx, 1)
    use = interior & ~near_bad
    plateaus = {}
    for t in DATASETS:                             # every dataset in which a pixel plateaus
        x = states[t]['x']
        inc = np.diff(np.concatenate([np.zeros((1, nr, nc)), x]), axis=0)
        plateaus[t] = np.where((inc[-1] < 0.2*inc[0]) & (x[-1] > 45e3), x[-1], np.nan)
    with np.errstate(all='ignore'):
        full = np.nanmedian(np.stack(list(plateaus.values())), axis=0)
        full_new_only = (np.all([~np.isfinite(plateaus[t]) for t in DATASETS_BASE], axis=0)
                         & np.isfinite(full))
    peak_base = np.max([states[t]['x'][-1] for t in DATASETS_BASE], axis=0)
    peak_all = np.max([states[t]['x'][-1] for t in DATASETS], axis=0)
    extrapolated = (peak_base < 20e3) & (peak_all > 20e3)     # high charge only in new data
    full = np.where(np.isfinite(full), full, np.nanmedian(full))
    lin = fits.getdata(CRDS/'jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)
    r0 = ROWS[0] - 1
    lin = lin[:, 64 + r0:64 + r0 + nr, 1024 + c0:1024 + c0 + nc]
    crds = lambda x: sum(lin[k]*x**k for k in range(1, len(lin)))     # no c0 (crds(0) = 0)
    dcrds = lambda x: sum(k*lin[k]*x**(k - 1) for k in range(1, len(lin)))
    # ghost = the uniform-illumination limit (CRDS linearity: flats, where sharing and spill
    # cancel): f_g = 1 - c1/crds'(Q) (slope 1 at Q = 0; the rate per pixel absorbs c1), as
    # g1 u + ... + gK u^K over 0-55 kDN (least squares). The legacy base (PRISM_GHOST_BASE=3):
    # 1 - 1/crds'(Q) with three terms over 0-45 kDN, then zeros.
    legacy = GHOST_BASE == '3'
    grid = np.linspace(1e3, 4.5e4 if legacy else 5.5e4, 40)[:, None, None]
    y = 1 - (1 if legacy else lin[1])/dcrds(np.broadcast_to(grid, (40, nr, nc)))
    u = np.broadcast_to(grid/U, y.shape)
    k_fit = 3 if legacy else N_GHOST
    A = np.stack([u**(k + 1) for k in range(k_fit)], -1)               # (40, r, c, k_fit)
    ghost = np.zeros((nr, nc, N_GHOST))
    for i in range(nr):
        for j in range(nc):
            ghost[i, j, :k_fit] = np.linalg.lstsq(A[:, i, j], y[:, i, j], rcond=None)[0]
    lam = {}
    for t in DATASETS + ('wasp39_in',):
        x = states[t]['x']
        inc = np.diff(np.concatenate([np.zeros((1, nr, nc)), crds(x)]), axis=0)
        lam[t] = np.where(x[1] < 25e3, inc[1], inc[0])     # first clean linearised increment
    white = {t: whitening(s['var'], s['cov']) for t, s in states.items()}
    spec = np.load(RUNS/'prism/spec_trunccrds_seg001.npz')
    wl = np.full(nc, np.nan)
    for j in range(nc):
        i = np.nonzero(spec['x'] == j + c0)[0]
        if len(i):
            wl[j] = spec['wavelengths'][i[0]]
    edges = np.round(np.arange(0.60, 2.0801, 0.04), 2)
    column_bin = np.where(np.isfinite(wl), np.clip(np.floor((wl - 0.60)/0.04 + 1e-9), 0,
                                                    len(edges) - 1), len(edges)).astype(int)
    # group cut (CRDS, groups kept by wasp39_truncation.py, zero fixed), for comparison
    kept = np.load(RUNS/'prism/trunc_groups.npy')[r0:r0 + nr, c0:c0 + nc].astype(int)
    lam_cut = {}
    for t, state in (('wasp39_in', 'wasp39_in'), ('wasp39_out', 'wasp39')):
        q = crds(states[state]['x'])
        tt = np.arange(1, q.shape[0] + 1)[:, None, None]
        k_used = tt <= np.maximum(kept, 1)[None]
        lam_cut[t] = np.where(k_used, q*tt, 0).sum(0)/np.where(k_used, tt**2, 0).sum(0)
    return dict(states=states, use=use, full=full, full_new_only=full_new_only,
                extrapolated=extrapolated, ghost=ghost, lam=lam, white=white,
                wl=wl, edges=edges, column_bin=column_bin, lam_cut=lam_cut, r0=r0, c0=c0,
                shape=(nr, nc))


def refusal(q, full, knee):
    """Fraction s of what arrives that a pixel with charge q refuses; knee = (Q_on, a, b), or
    (L, -, -) with REFUSAL 'exp'."""
    if REFUSAL == 'exp':
        return jnp.exp(-jnp.maximum(full - q, 0.)/knee[0])
    q_on, a, kb = knee
    x = (q - q_on)/(full - q_on)
    xs = jnp.clip(x, 1e-6, 1 - 1e-6)                   # safe powers (gradients at the ends)
    return jnp.where(x <= 0, 0., jnp.where(x >= 1, 1., 1 - (1 - xs**a)**kb))


def halo_kernel(shape, l_row, l_col):
    """Halo weights (n, n), [target, source] over the window, exp(-r) normalised over the plane
    without the source itself; sources beyond the window columns act through the nearest
    window column."""
    nr, nc = shape
    vcol = np.arange(-HALO_REACH, nc + HALO_REACH)
    dy = np.arange(nr)[:, None, None, None] - np.arange(nr)[None, None, :, None]
    dx = np.arange(nc)[None, :, None, None] - vcol[None, None, None, :]
    self_ = (dy == 0) & (dx == 0)                        # sqrt(0) has no derivative
    w = jnp.where(self_, 0., jnp.exp(-jnp.sqrt((dy/l_row)**2 + (dx/l_col)**2 + self_)))
    r = np.arange(-60, 61)
    r2 = (r[:, None]/l_row)**2 + (r[None]/l_col)**2
    total = jnp.exp(-jnp.sqrt(jnp.where(r2 > 0, r2, 1.))).sum() - np.exp(-1.)
    clamp = np.clip(vcol, 0, nc - 1)
    onto = (clamp[:, None] == np.arange(nc)[None]).astype(float)        # virtual -> window
    w = jnp.einsum('ijkv,vl->ijkl', w, onto)/total
    return w.reshape(nr*nc, nr*nc)


def simulate(lam, b, g, full, knee, bloom, n_groups, n_sub, tau):
    """Recorded counts (without bias) at the end of each group (groups, rows, columns).
    b (3, 2 or 3, rows, columns): sharing coefficients per orientation (u, u^2[, u^SHARE_POW]);
    g (3, rows, columns);
    knee (Q_on, a, b); bloom (5,): w_(row-1), w_(row+1), w_h, w_d, w_lost.
    What arrives at p, A_p = lambda_p + I_p, leaves it towards neighbour p + off as
    c_off,p A_p, c_off,p = s_p spill_off,p + (1 - s_p) phi_off,p; the incoming I solves
    (1 - C) I = C lambda exactly (dense solve over the window, implicit derivatives).
    With HALO, bloom has 8 entries: the last three are (eta, L_row, L_col): eta w_lost of what a
    pixel refuses lands on the others with weights exp(-r), r = |(dy/L_row, dx/L_col)|,
    normalised over the plane (what falls outside the window is lost); the columns beyond the
    window send as the nearest window column (the spectrum changes slowly along them)."""
    shape = lam.shape
    n = lam.size
    if HALO:
        kernel = halo_kernel(shape, bloom[6], bloom[7])
    spill = jnp.stack([bloom[i]*w*2 if i < 2 else bloom[i]*w
                       for (_, _, w, i) in DIRECTIONS])         # row +-1: whole share each
    rows, cols = np.indices(shape)
    links = []                                                 # (sources, targets) per offset
    for (dy, dx), _, _, _ in DIRECTIONS:
        ok = ((rows + dy >= 0) & (rows + dy < shape[0]) & (cols + dx >= 0)
              & (cols + dx < shape[1])).ravel()
        src = np.nonzero(ok)[0]
        links.append((src, src + dy*shape[1] + dx))

    def flow(c, lam, kh):
        """Incoming charge I with I = C (lam + I); c (8, rows, columns); kh (rows, columns):
        fraction of what arrives sent into the halo (None without HALO)."""
        def apply(v):
            out = sum(shift(c[i]*v, dy, dx) for i, ((dy, dx), _, _, _)
                      in enumerate(DIRECTIONS))
            if kh is not None:
                out = out + (kernel @ (kh*v).ravel()).reshape(shape)
            return out

        def matrix():
            c0 = jax.lax.stop_gradient(c)
            C = jnp.zeros((n, n))
            for i, (src, tgt) in enumerate(links):
                C = C.at[tgt, src].add(c0[i].ravel()[src])
            if kh is not None:
                C = C + jax.lax.stop_gradient(kernel*kh.ravel()[None, :])
            return jnp.eye(n) - C

        def solve(matvec, rhs):
            return jnp.linalg.solve(matrix(), rhs.ravel()).reshape(shape)

        def transpose_solve(vecmat, rhs):                  # reverse mode
            return jnp.linalg.solve(matrix().T, rhs.ravel()).reshape(shape)

        return jax.lax.custom_linear_solve(lambda v: v - apply(v), apply(lam), solve,
                                           transpose_solve)

    def rate(q):
        u = q/U
        s = refusal(q, full, knee)
        room = jnp.stack([ROOM0 + 1 - shift(s, -dy, -dx)       # outside the window: room
                          for (dy, dx), _, _, _ in DIRECTIONS])
        weight = spill[:, None, None]*room
        spill_p = weight/weight.sum(0)*spill.sum()
        f_g = jnp.clip(sum(g[k]*u**(k + 1) for k in range(len(g))), 0., 1.)
        poly = [b[o, 0]*u + b[o, 1]*u**2 + (b[o, 2]*u**SHARE_POW if b.shape[1] > 2 else 0.)
                for o in range(3)]
        f = [1 - jnp.exp(-jnp.maximum(poly[o], 0.)) for o in range(3)]
        total = f[0] + f[1] + f[2] + f_g
        norm = jnp.maximum(total, 1.)
        c = jnp.stack([s*spill_p[i] + (1 - s)*f[o]/norm*w
                       for i, (_, o, w, _) in enumerate(DIRECTIONS)])
        kh = s*bloom[4]*bloom[5] if HALO else None
        return (1 - s)*(lam + flow(c, lam, kh))*(1 - total/norm)

    def group(q, dt):
        def step(q, _):
            q_mid = q + 0.5*dt*rate(q)
            return q + dt*rate(q_mid), None

        q, _ = jax.lax.scan(step, q, None, length=n_sub)
        return q, q

    dts = jnp.full(n_groups, 1.0/n_sub).at[0].set((1 + tau)/n_sub)
    _, x = jax.lax.scan(group, jnp.zeros_like(lam), dts)
    return x


def g_shape_prior(g_shape):
    """Whitened prior of the global shape shift: log stretch N(0, 0.5), shared terms N(0, 3)."""
    return g_shape/jnp.r_[0.5, jnp.full(len(g_shape) - 1, 3.)]


def layout(n, datasets, n_ghost=None, halo=None, detector=True, g_shape=None):
    """Parameter names and shapes, in order (detector block, tau, per-dataset lambda and bias)."""
    n_ghost = N_GHOST if n_ghost is None else n_ghost
    halo = HALO if halo is None else halo
    g_shape = G_SHAPE if g_shape is None else g_shape
    sizes = [('b_log', (3, 2, n)), ('e_g', (n_ghost, n)), ('e_full', (n,)), ('full_z', ()),
             ('z_on', ()), ('alpha', ()), ('beta', ()), ('bloom_logit', (4,))] + (
                 [('halo', (3,))] if halo else []) + (
                 [('g_shape', (1 + g_shape,))] if g_shape else []) if detector else []
    sizes += [('tau', (len(datasets),))]
    sizes += [(f'e_{k}_{t}', (n,)) for t in datasets for k in ('lam', 'bias')]
    return sizes


def warm_values(old, n, datasets):
    """Parameters of an earlier fit (theta) by name, trying the layouts used so far (base or
    all datasets, ghost order N_GHOST or 3, with or without halo, without or with the shape shift;
    the current settings first, as two layouts can have the same size); None when none matches."""
    for ds in (DATASETS_BASE, datasets):
        for n_ghost, halo, g_shape in itertools.product((N_GHOST, 3), (True, False),
                                                         sorted({0, G_SHAPE})):
            sizes = layout(n, ds, n_ghost, halo, g_shape=g_shape)
            if sum(int(np.prod(sh)) for _, sh in sizes) != old.size:
                continue
            values, i = {}, 0
            for name, sh in sizes:
                k = int(np.prod(sh))
                values[name] = old[i:i + k].reshape(sh)
                i += k
            values['tau'] = dict(zip(ds, values['tau']))
            return values, halo
    return None, None


class Problem:
    """Whitened residuals of a set of datasets (use pixels, all groups) and of the priors, as
    a function of one parameter vector. Parameters (n = pixels in the likelihood):
    b_log (3, 2, n): b = B0 exp(b_log), prior b_log ~ N(0, 1.5); bloom_logit (4,): softmax of
    (logits + log BLOOM0[:4], log BLOOM0[4]), prior N(0, 2); e_g (N_GHOST, n): g = CRDS ghost +
    0.2 e_g; full_z: F = F_REF + 1000 full_z, N(0, 3); e_full (n): F_p = F + 600 e_full;
    z_on: Q_on = Q_LO + (F - Q_LO) sigmoid(z_on), N(0, 2); alpha, beta: a = 1 + exp(alpha),
    b = 1 + exp(beta), N(0, 2); tau (datasets): N(0, 0.1);
    per dataset e_lam (n): lambda_0 (1 + 0.01 e_lam), N(0, 30); e_bias (n): 60 e_bias, N(0, 1).
    With detector (a dict of the first five), only tau, e_lam and e_bias are free."""

    def __init__(self, P, datasets, detector=None):
        self.P, self.datasets, self.detector = P, datasets, detector
        use = P['use']
        self.idx = np.nonzero(use.ravel())[0]
        n, shape = len(self.idx), P['shape']
        self.n, self.shape = n, shape
        # light map of the pixels outside the likelihood (padding ring): the dataset's own (for
        # wasp39_in its own in-transit light, so the ring dims in transit as the sky does)
        self.lam_key = {t: t for t in datasets}
        self.obs = {}
        for t in datasets:
            x = P['states'][t]['x']
            d = np.diff(np.concatenate([np.zeros((1,) + shape), x]), axis=0)
            white = P['white'][t].reshape(-1, *P['white'][t].shape[2:])[self.idx]
            self.obs[t] = (jnp.asarray(d.reshape(len(d), -1)[:, self.idx]), jnp.asarray(white))
        self.lam0 = {t: jnp.asarray(P['lam'][self.lam_key[t]]) for t in datasets}
        self.n_sub = {t: int(np.clip(np.ceil(np.percentile(P['lam'][self.lam_key[t]][use], 99.5)
                                             / STEP_DN), 2, N_SUB_MAX)) for t in datasets}
        self.ghost0 = jnp.asarray(np.moveaxis(P['ghost'], -1, 0))
        self.full0 = jnp.asarray(P['full'])
        sizes = layout(n, datasets, detector=not detector)
        self.sizes = sizes
        self.n_par = int(sum(np.prod(s) for _, s in sizes))
        self.offsets = dict(zip([name for name, _ in sizes],
                                zip(np.cumsum([0] + [int(np.prod(s)) for _, s in sizes]),
                                    [int(np.prod(s)) for _, s in sizes])))
        print('steps per group', self.n_sub, f'; {self.n_par} parameters', flush=True)

    def unpack(self, theta):
        out, i = {}, 0
        for name, s in self.sizes:
            k = int(np.prod(s))
            out[name] = theta[i:i + k].reshape(s)
            i += k
        if self.detector:
            out.update(self.detector)
        return out

    def pack(self, values):
        return jnp.concatenate([jnp.ravel(jnp.asarray(values[name])) for name, _ in self.sizes])

    def put(self, base, values):
        return base.ravel().at[self.idx].set(values).reshape(self.shape)

    def physical(self, v):
        b = jnp.zeros((3, 2) + self.shape).reshape(3, 2, -1).at[..., self.idx].set(
            B0*jnp.exp(v['b_log'])).reshape((3, 2) + self.shape)
        if G_SHAPE:
            s = jnp.exp(v['g_shape'][0])
            common = [GHOST_SCALE*v['g_shape'][1 + k] if k < G_SHAPE else 0.
                      for k in range(N_GHOST)]
            base = [self.ghost0[k]*s**(k + 1) for k in range(N_GHOST)]
        else:
            common, base = [0.]*N_GHOST, list(self.ghost0)
        g = jnp.stack([self.put(base[k], base[k].ravel()[self.idx] + common[k]
                                + GHOST_SCALE*v['e_g'][k]) for k in range(N_GHOST)])
        full = F_REF + 1000.*v['full_z'] + self.put(self.full0 - F_REF, 600.*v['e_full'])
        logits = jnp.concatenate([v['bloom_logit'], jnp.zeros(1)]) + jnp.log(BLOOM0)
        bloom = jax.nn.softmax(jnp.where(jnp.asarray(SPLIT_ON), logits, -1e30))
        if HALO:
            bloom = jnp.concatenate([bloom, jax.nn.sigmoid(v['halo'][:1]),
                                     HALO_L0*jnp.exp(v['halo'][1:])])
        f_global = F_REF + 1000.*v['full_z']
        q_on = (Q_LO + (f_global - Q_LO)*jax.nn.sigmoid(v['z_on']) if Q_ON_FIX is None
                else jnp.asarray(Q_ON_FIX))
        knee = (q_on, 1 + jnp.exp(v['alpha']), 1 + jnp.exp(v['beta']))
        if REFUSAL == 'exp':
            knee = (L0_EXP*jnp.exp(v['alpha']), 0., 0.)
        return b, g, full, knee, bloom

    def lam(self, v, t):
        l0 = self.lam0[t]
        return self.put(l0, l0.ravel()[self.idx]*(1 + 0.01*v[f'e_lam_{t}']))

    def data_residual(self, v, i, t):
        """Whitened residuals of dataset t (groups x pixels, flattened)."""
        b, g, full, knee, bloom = self.physical(v)
        d, white = self.obs[t]
        x = simulate(self.lam(v, t), b, g, full, knee, bloom, d.shape[0], self.n_sub[t],
                     v['tau'][i])
        m = jnp.diff(jnp.concatenate([jnp.zeros((1,) + self.shape), x]), axis=0)
        m = m.reshape(len(m), -1)[:, self.idx].at[0].add(60.*v[f'e_bias_{t}'])
        return jnp.einsum('pkl,lp->kp', white, d - m).ravel()

    def prior(self, v):
        prior = [v['tau']/0.1] + [v[f'e_lam_{t}']/30 for t in self.datasets] + [
            v[f'e_bias_{t}'] for t in self.datasets]
        if not self.detector:
            prior += [v['b_log'].ravel()/1.5, v['bloom_logit']/2, v['e_g'].ravel(), v['e_full'],
                      jnp.atleast_1d(v['full_z'])/3,
                      jnp.stack([v['z_on'], v['alpha'], v['beta']])/2]
            if HALO:
                prior += [v['halo']/jnp.array([3., 1., 1.])]
            if G_SHAPE:
                prior += [g_shape_prior(v['g_shape'])]
            # barriers against numerical blow-up only (well beyond any fitted value so far)
            prior += [BARRIER*jax.nn.relu(jnp.abs(v['b_log'].ravel()) - 12.),
                      BARRIER*jax.nn.relu(jnp.abs(v['e_g'].ravel()) - 50.),
                      BARRIER*jax.nn.relu(jnp.abs(v['e_full']) - 20.)]
        return jnp.concatenate(prior)

    def residuals(self, theta, split=False):
        v = self.unpack(theta)
        parts = {t: self.data_residual(v, i, t) for i, t in enumerate(self.datasets)}
        parts['prior'] = self.prior(v)
        return parts if split else jnp.concatenate(list(parts.values()))

    def jacobian(self):
        """Jacobian of residuals() by blocks: each dataset only through the detector, tau and
        its own lambda and bias (forward mode over about half of the parameters)."""
        blocks = []
        for i, t in enumerate(self.datasets):
            other = {f'e_{k}_{u}' for u in self.datasets if u != t for k in ('lam', 'bias')}
            cols = np.concatenate([np.arange(o, o + k) for name, (o, k) in self.offsets.items()
                                   if name not in other])

            def part(sub, theta, cols=cols, i=i, t=t):
                return self.data_residual(self.unpack(theta.at[cols].set(sub)), i, t)
            blocks.append((cols, jax.jit(jax.jacfwd(part))))
        prior = jax.jit(jax.jacfwd(lambda theta: self.prior(self.unpack(theta))))

        def jac(theta):
            rows = []
            for cols, fn in blocks:
                j = np.asarray(fn(theta[cols], theta))
                full = np.zeros((len(j), self.n_par))
                full[:, cols] = j
                rows.append(full)
            return np.concatenate(rows + [np.asarray(prior(theta))])
        return jac


def levenberg_marquardt(problem, theta, iterations, t0, label, checkpoint=None):
    """Damped Gauss-Newton on the whitened residuals; exact Jacobian (forward mode)."""
    res = jax.jit(problem.residuals)
    jac = problem.jacobian()
    r = res(theta)
    cost, mu = float(r @ r), 1e-3
    for it in range(iterations):
        J = np.asarray(jac(theta))
        r = np.asarray(r)
        A, grad = J.T @ J, J.T @ r
        D = np.maximum(np.diag(A), 1e-12)
        for _ in range(20):
            step = -np.linalg.solve(A + mu*np.diag(D), grad)
            step = np.clip(step, -MAX_STEP, MAX_STEP)       # trust region, per parameter
            r_new = res(theta + step)
            new = float(r_new @ r_new)
            if np.isfinite(new) and new < cost:
                theta, r, mu = theta + step, r_new, max(mu/3, 1e-9)
                break
            mu *= 4
        else:
            print(f'{label}: no improving step at iteration {it}', flush=True)
            break
        rel = (cost - new)/cost
        cost = new
        print(f'{label} iteration {it}: chi2 + prior {cost:.8g} (-{rel:.2e}), mu {mu:.1e}; '
              f'{time.time() - t0:.0f} s', flush=True)
        if checkpoint:
            np.savez(checkpoint, theta=np.asarray(theta))
        if rel < 1e-6:
            break
    return theta


def main():
    global ROOM0, Q_ON_FIX
    directory, prefix = sys.argv[1:3]
    if len(sys.argv) > 9:
        ROOM0 = float(sys.argv[9])
    if len(sys.argv) > 10 and sys.argv[10] != '-':
        Q_ON_FIX = float(sys.argv[10])
    iterations = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    col_range = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else None
    move = len(sys.argv) > 7 and sys.argv[7] != '-'
    q_on0 = float(sys.argv[7]) if move else 22000.
    if len(sys.argv) > 6 and sys.argv[6] != '-':
        for name in sys.argv[6].split(','):
            SPLIT_ON[SPLIT_NAMES.index(name)] = False
    t0 = time.time()
    P = prepare(directory, col_range)
    use = P['use']
    n_obs = {t: int(use.sum())*P['states'][t]['x'].shape[0] for t in P['states']}
    print(f'{int(use.sum())} pixels; observations {n_obs}; blocks '
          f"{ {t: s['blocks'] for t, s in P['states'].items()} }; {time.time() - t0:.0f} s",
          flush=True)
    prob = Problem(P, DATASETS)
    n = prob.n
    start = {'b_log': jnp.zeros((3, 2, n)), 'e_g': jnp.zeros((N_GHOST, n)), 'full_z': 0.,
             'e_full': jnp.asarray((P['full'].ravel()[prob.idx] - F_REF)/600.),
             'z_on': np.log((q_on0 - Q_LO)/(F_REF - q_on0)), 'alpha': 0., 'beta': 0.,
             'bloom_logit': jnp.zeros(4), 'halo': jnp.array([-3., 0., 0.]),
             'tau': jnp.zeros(len(DATASETS))}
    if G_SHAPE:
        start['g_shape'] = jnp.zeros(1 + G_SHAPE)
    start.update({f'e_{k}_{t}': jnp.zeros(n) for k in ('lam', 'bias') for t in DATASETS})
    theta = prob.pack(start)
    if len(sys.argv) > 8 and sys.argv[8] != '-':
        # warm start from a linear-knee fit (16bb70a layout: log_width where z_on, alpha,
        # beta now are); the linear knee is Q_on = F - W, a = b = 1
        # or from a knee fit (same layout)
        old = np.load(sys.argv[8])['theta']
        known, had_halo = warm_values(old, n, DATASETS)
        if known is not None:
            # by name: new ghost orders start at 0, new datasets at their data, a new halo weak
            v0 = {k: np.array(x) for k, x in start.items()}
            for name, x in known.items():
                if name == 'tau':
                    v0['tau'] = np.array([x.get(t, 0.) for t in DATASETS])
                elif name == 'e_g':
                    if GHOST_BASE == '3':
                        v0['e_g'][:len(x)] = x[:N_GHOST]   # else: start at the CRDS limit
                elif name in v0:
                    v0[name] = x
            if HALO and not had_halo:
                v0['halo'] = np.array([-7., 0., 0.])
            reset = os.environ.get('PRISM_WARM_RESET', '1') == '1'
            if set(DATASETS) != set(DATASETS_BASE) and reset:
                # pixels full only in the new datasets: full well from their plateau; pixels the
                # base datasets never took above 20 kDN: sharing and ghost back to the prior (the
                # base fit could set them freely, and did, to absorb misfit elsewhere)
                f_global = F_REF + 1000*float(v0['full_z'])
                new_full = P['full_new_only'].ravel()[prob.idx]
                v0['e_full'] = np.where(new_full, (P['full'].ravel()[prob.idx] - f_global)/600,
                                        v0['e_full'])
                ext = P['extrapolated'].ravel()[prob.idx]
                v0['e_g'] = np.where(ext[None], 0., v0['e_g'])
                v0['b_log'] = np.where(ext[None, None], 0., v0['b_log'])
                print(f'full wells from new plateaus: {int(new_full.sum())} pixels; sharing and '
                      f'ghost reset (below 20 kDN in the base data, above in new): '
                      f'{int(ext.sum())} pixels', flush=True)
            old = np.asarray(prob.pack(v0))
            print(f'warm start by name ({len(known)} blocks; halo before: {had_halo})', flush=True)
        k = 10*n + 1
        if HALO and old.size == prob.n_par - 3:          # fit without halo: start a weak one
            old = np.r_[old[:k + 7], -7., 0., 0., old[k + 7:]]
        full_g = F_REF + 1000*old[k - 1]
        q_on = full_g - np.exp(old[k])
        theta = jnp.asarray(old if old.size == prob.n_par else
                            np.r_[old[:k], np.log((q_on - Q_LO)/(full_g - q_on)), -5., -5.,
                                  old[k + 1:]])
    warm = len(sys.argv) > 8 and sys.argv[8] != '-'
    target = Q_ON_FIX if Q_ON_FIX is not None else (q_on0 if warm and move else None)
    v0 = prob.unpack(theta)
    if REFUSAL == 'exp' and warm and (float(v0['z_on']) != 0 or float(v0['beta']) != 0):
        # from a knee fit: the length L whose exponential best matches its refusal curve
        full_g = F_REF + 1000*float(v0['full_z'])
        q = np.linspace(Q_LO, full_g, 400)
        q_on_s = (Q_LO + (full_g - Q_LO)/(1 + np.exp(-float(v0['z_on']))) if Q_ON_FIX is None
                  else Q_ON_FIX)
        x = np.clip((q - q_on_s)/(full_g - q_on_s), 0, 1)
        s0 = 1 - (1 - x**(1 + np.exp(float(v0['alpha']))))**(1 + np.exp(float(v0['beta'])))
        lengths = np.linspace(200., 5000., 481)
        miss = [np.sum((np.exp(-(full_g - q)/el) - s0)**2) for el in lengths]
        el = lengths[int(np.argmin(miss))]
        v0['alpha'], v0['z_on'], v0['beta'] = np.log(el/L0_EXP), 0., 0.
        theta = prob.pack(v0)
        print(f'exponential refusal: starting L {el:.0f} DN', flush=True)
    if target is not None and REFUSAL != 'exp':
        # move Q_on to target and start the shape (a, b) where the refusal curve best
        # matches the starting one
        v0 = prob.unpack(theta)
        full_g = F_REF + 1000*float(v0['full_z'])
        q = np.linspace(Q_LO, full_g, 400)
        q_on_free = Q_LO + (full_g - Q_LO)/(1 + np.exp(-float(v0['z_on'])))
        s0 = np.asarray(refusal(q, full_g, (q_on_free, 1 + np.exp(float(v0['alpha'])),
                                            1 + np.exp(float(v0['beta'])))))
        grid = [(al, be) for al in np.linspace(-5, 5, 41) for be in np.linspace(-5, 5, 41)]
        miss = [np.sum((np.asarray(refusal(q, full_g, (target, 1 + np.exp(al),
                                                        1 + np.exp(be)))) - s0)**2)
                for al, be in grid]
        v0['alpha'], v0['beta'] = grid[int(np.argmin(miss))]
        v0['z_on'] = np.log((target - Q_LO)/(full_g - target))
        theta = prob.pack(v0)
        print(f'Q_on {target:.0f} (fixed: {Q_ON_FIX is not None}): starting alpha, beta '
              f'{v0["alpha"]:.2f}, '
              f'{v0["beta"]:.2f}', flush=True)
    theta = levenberg_marquardt(prob, theta, iterations, t0, 'OOT fit',
                                checkpoint=f'{prefix}_ckpt.npz')
    parts = {k: np.asarray(v) for k, v in prob.residuals(theta, split=True).items()}
    chi2 = {t: float(parts[t] @ parts[t])/n_obs[t] for t in DATASETS}
    chi2_group = {t: (parts[t].reshape(-1, n)**2).mean(1).round(2).tolist() for t in DATASETS}
    v = prob.unpack(theta)
    b, g, full, knee, bloom = prob.physical(v)
    knee = [float(k) for k in knee]
    b_use = B0*np.exp(np.asarray(v['b_log']))
    print('chi2/obs', {t: round(c, 2) for t, c in chi2.items()}, flush=True)
    print('chi2/obs per group', chi2_group, flush=True)
    print('sharing b (h, v, d x u, u^2): median', np.median(b_use, -1).round(4).tolist(),
          '; 10-90th percentiles', np.percentile(b_use, [10, 90], -1).round(4).tolist(),
          f'; bloom (row-1, row+1, h, d, lost) {np.asarray(bloom).round(3).tolist()}'
          f"; full well {F_REF + 1000*float(v['full_z']):.0f} (per pixel rms "
          f"{600*float(np.std(v['e_full'])):.0f}); knee Q_on {knee[0]:.0f}, a {knee[1]:.3f}, "
          f"b {knee[2]:.3f}; tau "
          f"{np.asarray(v['tau']).round(3).tolist()}",
          flush=True)
    # WASP-39 b in transit (flat bottom), detector fixed: lambda, bias, tau free
    detector = {k: v[k] for k in DETECTOR if k in v}
    prob_in = Problem(P, ('wasp39_in',), detector)
    start_in = {'tau': v['tau'][DATASETS.index('wasp39')][None],
                'e_lam_wasp39_in': v['e_lam_wasp39'] - 2.0, 'e_bias_wasp39_in': v['e_bias_wasp39']}
    theta_in = levenberg_marquardt(prob_in, prob_in.pack(start_in), iterations, t0,
                                   'in-transit fit (detector fixed)')
    r_in = np.asarray(prob_in.residuals(theta_in, split=True)['wasp39_in'])
    chi2_in = float(r_in @ r_in)/n_obs['wasp39_in']
    lam_out = np.asarray(prob.lam(v, 'wasp39'))
    lam_in = np.asarray(prob_in.lam(prob_in.unpack(theta_in), 'wasp39_in'))
    delta = np.full(len(P['edges']) + 1, np.nan)
    rows = slice(10 - P['r0'], 21 - P['r0'])
    for i in range(len(P['edges'])):
        cols = np.r_[False, P['column_bin'][1:-1] == i, False]
        if cols.any():
            delta[i] = 1 - lam_in[rows][:, cols].sum()/lam_out[rows][:, cols].sum()
    soss = {o: np.load(RUNS/f'soss/spectrum_self_ld_order{o}.npz') for o in (1, 2)}
    soss_depth = {round(e, 2): d for o in (2, 1) for e, d in zip(soss[o]['edges'][:-1],
                                                                 soss[o]['depth'])}
    depths = depth_bins(delta, P, soss_depth)
    print(f'in transit chi2/obs {chi2_in:.2f}; depths: model - SOSS rms '
          f"{depths['model_minus_soss_rms']:.0f} (mean {depths['model_minus_soss_mean']:.0f}); "
          f"cut - SOSS rms {depths['cut_minus_soss_rms']:.0f} (mean "
          f"{depths['cut_minus_soss_mean']:.0f})", flush=True)
    for row in depths['table']:
        print('   ', {k: round(x) if k != 'bin' else x for k, x in row.items()}, flush=True)
    results = dict(settings=dict(U=U, STEP_DN=STEP_DN, CLIP=CLIP, B0=B0, OOT=OOT,
                                 refusal=REFUSAL, halo=HALO, room0=ROOM0, q_on_fix=Q_ON_FIX,
                                 split_on=SPLIT_ON.tolist(),
                                 IN_TRANSIT=IN_TRANSIT, iterations=iterations,
                                 col_range=col_range),
                   n_obs=n_obs, blocks={t: s['blocks'] for t, s in P['states'].items()},
                   chi2_per_obs=chi2, chi2_per_obs_group=chi2_group,
                   b_median=np.median(b_use, -1).tolist(), knee=knee,
                   halo=np.asarray(v['halo']).tolist() if HALO else None, q_on_start=q_on0,
                   bloom=np.asarray(bloom).tolist(),
                   full_well=F_REF + 1000*float(v['full_z']),
                   full_well_pixel_rms=600*float(np.std(v['e_full'])),
                   tau=np.asarray(v['tau']).tolist(), chi2_in=chi2_in, depths=depths)
    json.dump(results, open(f'{prefix}.json', 'w'), indent=1)
    np.savez_compressed(f'{prefix}_fit.npz', theta=np.asarray(theta),
                        theta_in=np.asarray(theta_in), lam_out=lam_out, lam_in=lam_in,
                        b=np.asarray(b), g=np.asarray(g), full=np.asarray(full),
                        bloom=np.asarray(bloom))
    print(f'saved {prefix}; {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
