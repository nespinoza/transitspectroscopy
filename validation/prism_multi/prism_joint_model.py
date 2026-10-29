"""One detector model for several PRISM TSOs (compact ramps of prism_reduce_ramps.py): per-pixel
non-linearity shared by all datasets, flux-driven charge exchange, and blooming of full pixels.

Median ramp x_k of each dataset (over all its blocks; for WASP-39 b also in and out of transit).
In increments, for pixel p of dataset d and group k (x_(-1) = 0):

  x_k - x_(k-1) = lambda_dp - sum_j a_pj [P_j(x_k) - P_j(x_(k-1))]
                  + sum_(q neighbour) kappa_o(c) m_pq (Q_q - Q_p)/S
                  + sum_off c_off lambda_d,(p-off) f_d,(p-off),k + z_dp [k = 0]

- g_p(x) = x + sum_(j=2..4) a_pj P_j(x), P_j(x) = (T/2)(T_j(u) - T_j(-1)), u = 2x/T - 1: the
  pixel's own response (classical non-linearity), the same in every dataset; g'(0) = 1
  (a_2 = (9 a_3 - 16 a_4)/4: two free coefficients per pixel, ridge SIGMA_A), plus a knee
  shared by all pixels, sum_l beta_l max(0, x - F_p - u_l) (F_p the pixel's full well, knots
  u_l = KNEE_KNOTS below it): the response bends sharply near full well.
- lambda_dp: linear rate of the pixel in the dataset at low counts (per group time).
- exchange (Hirata & Choi 2020, PASP 132, 014501: effective-area change, charge conserving): the
  8 neighbours, orientations h, v, d, kappa_o(c) = sum_n kappa_on c^n (n < KAPPA_DEGREE),
  c = mean charge of the pair / S, m_pq the mean linear rate of the pair (current lambda), Q the
  CRDS-linearised mid-group charge.
- blooming: a full pixel q keeps receiving photons, lambda_q f_qk in interval k (f the fraction
  of the interval it is full: from the data, no parameters, as in wasp39_blooming_model.py);
  a share c_off >= 0 of it is collected by the pixel at offset off (rows +-SPILL_ROWS, columns
  +-SPILL_COLUMNS); eta = sum c_off; the rest is not seen.
- z_dp: group-0 bias residual (superbias), ridge SIGMA_Z.
A pixel's own intervals that end within FULL_MARGIN of its full well are not used as its
equations (the recorded plateau carries no information on g); its photons still enter through
the blooming of its neighbours. In transit, the groups used are those of the out-of-transit ramp
(KEEP_FROM), so that both states are fitted with the same equations. Weights: read and photon noise of the medians, plus FLOOR x the
increment. Global unknowns (a, kappa, c) and local ones (lambda, z) are solved jointly (sparse
normal equations), c >= 0 by an active set; m and the sources' lambda are iterated.

Tests: (1) each dataset held out: a, kappa, c from the others, only lambda, z fitted to it;
against CRDS linearity (no exchange, no blooming) and against g fitted to it alone;
(2) WASP-39 b depths (column sums, rows 10-20, 0.04 um bins, minus SOSS) with the model from the
other four datasets and from all five, against CRDS linearity with the group cut
(trunc_groups.npy).
  python prism_joint_model.py <ramps dir> <out prefix>
"""
import sys, json, glob, time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from astropy.io import fits

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[0]/'runs/wasp39'
CRDS = Path.home()/'crds_cache/references/jwst/nirspec'
ROWS, COLS = (9, 22), (40, 206)                    # subarray rows/columns modelled
S, READ, GAIN, FLOOR = 1e4, 7.2, 1.41, 1e-3
SIGMA_A, SIGMA_Z, FULL_MARGIN, FULL_TOLERANCE = 0.05, 50., 1000., 300.
KAPPA_DEGREE, SPILL_ROWS, SPILL_COLUMNS, ITERATIONS = 3, 3, 1, 4
KNEE_KNOTS = np.array([-15000., -10000., -6000., -3500., -2000.])
KEEP_FROM = {'wasp39_in': 'wasp39_out'}
NEIGHBOURS = [((0, -1), 0), ((0, 1), 0), ((-1, 0), 1), ((1, 0), 1),
              ((-1, -1), 2), ((-1, 1), 2), ((1, -1), 2), ((1, 1), 2)]
SPILL = [(dy, dx) for dy in range(-SPILL_ROWS, SPILL_ROWS + 1)
         for dx in range(-SPILL_COLUMNS, SPILL_COLUMNS + 1) if (dy, dx) != (0, 0)]
TAGS = ('kepler51', 'toi3714', 'ph2', 'wasp39', 'hats72')
SEGMENTS = np.cumsum([0, 5400, 5400, 5350, 5350])          # WASP-39 b integrations
STATES = {'wasp39_in': [(SEGMENTS[2] + 500, SEGMENTS[2] + 3500)],
          'wasp39_out': [(1000, SEGMENTS[1]), (SEGMENTS[3] + 1000, SEGMENTS[4])]}


def load(directory):
    """Median ramps (groups, rows, columns) of the modelled region, integrations used, bad pixels
    (CRDS masks of any dataset, or Kepler-51 increment 0 more than 500 DN off increment 1)."""
    ramps, counts, masks = {}, {}, []
    for tag in TAGS:
        files = sorted(glob.glob(f'{directory}/ramps_{tag}_*.npz'))
        files = [f for f in files if '.part' not in f]
        blocks, first, block = [], [], None
        for f in files:
            a = np.load(f)
            r0, c0 = ROWS[0] - int(a['rows'][0]), COLS[0] - int(a['cols'][0])
            # one ring of neighbours around the region
            blocks.append(a['ramps'][:, :, r0 - 1:r0 + ROWS[1] - ROWS[0] + 1,
                                     c0 - 1:c0 + COLS[1] - COLS[0] + 1])
            first.append(a['first_int'])
            block = int(a['block'])
            masks.append(a['mask_dq'][r0 - 1:r0 + ROWS[1] - ROWS[0] + 1,
                                      c0 - 1:c0 + COLS[1] - COLS[0] + 1] != 0)
        blocks, first = np.concatenate(blocks), np.concatenate(first)
        ramps[tag] = np.median(blocks, axis=0).astype(float)
        counts[tag] = len(first)*block
        if tag == 'wasp39':
            for state, ranges in STATES.items():
                use = np.any([(first >= a) & (first + block <= b) for a, b in ranges], axis=0)
                ramps[state] = np.median(blocks[use], axis=0).astype(float)
                counts[state] = int(use.sum())*block
        del blocks
    x = ramps['kepler51']
    bad = np.any(masks, axis=0) | (np.abs(2*x[0] - x[1]) > 500)
    return ramps, counts, bad


def poly(x, j, top):
    u = 2*x/top - 1
    return top/2*(np.cos(j*np.arccos(np.clip(u, -1, 1))) - (-1)**j)


class Problem:
    """Equations of a set of datasets on the region (with a ring of neighbours)."""

    def __init__(self, ramps, counts, bad, full, top, lin):
        self.ramps, self.counts, self.full, self.top = ramps, counts, full, top
        nr, nc = ramps['kepler51'].shape[1:]
        self.shape = (nr, nc)
        interior = np.zeros((nr, nc), bool)
        interior[1:-1, 1:-1] = True
        near_bad = np.zeros_like(bad)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                near_bad |= np.roll(np.roll(bad, dy, 0), dx, 1)
        self.use = interior & ~near_bad
        self.pixels = np.flatnonzero(self.use)
        self.index = -np.ones(nr*nc, int)
        self.index[self.pixels] = np.arange(len(self.pixels))
        self.crds = {t: sum(lin[k]*x**k for k in range(len(lin))) for t, x in ramps.items()}

    def fill(self, tag):
        """Fraction of each interval a pixel is full (from the data; wasp39_blooming_model)."""
        x, full = self.ramps[tag], self.full
        xz = np.concatenate([np.zeros((1,) + x.shape[1:]), x])
        increments = np.diff(xz, axis=0)
        below = xz[1:] < full - FULL_TOLERANCE
        rate = np.maximum.accumulate(np.where(below, increments, 0.), axis=0)
        rate = np.where(rate > 0, rate, np.maximum(increments[0], 1.))
        rate = np.concatenate([rate[:1], rate[:-1]])
        f = np.where(below, 0., np.clip(1 - (full - xz[:-1])/rate, 0., 1.))
        return np.where(xz[:-1] >= full - FULL_TOLERANCE, 1., f)

    def equations(self, tag, lam, own_g):
        """Rows of one dataset: target, weights, design pieces. lam: current (rows, columns)
        linear rates of the dataset (exchange m and blooming sources)."""
        x, q = self.ramps[tag], self.crds[tag]
        n_groups = x.shape[0]
        xz = np.concatenate([np.zeros((1,) + x.shape[1:]), x])
        qz = np.concatenate([np.zeros((1,) + x.shape[1:]), q])
        keep = (self.ramps[KEEP_FROM.get(tag, tag)] < self.full - FULL_MARGIN) & self.use[None]
        k, r, c = np.nonzero(keep)
        y = (xz[1:] - xz[:-1])[k, r, c] if own_g else (qz[1:] - qz[:-1])[k, r, c]
        dq = np.maximum((qz[1:] - qz[:-1])[k, r, c], 0)
        var = ((2*READ**2 + dq/GAIN)*np.pi/2/self.counts[tag]
               + (FLOOR*np.maximum(dq, np.abs((qz[1] - qz[0])[r, c])))**2)
        d = {j: poly(xz[1:], j, self.top)[k, r, c] - poly(xz[:-1], j, self.top)[k, r, c]
             for j in (2, 3, 4)}
        dP = np.stack([d[3] + 9/4*d[2], d[4] - 4*d[2]], -1)          # g'(0) = 1
        u = xz - self.full[None]
        H = np.stack([np.maximum(0, u - knot) for knot in KNEE_KNOTS], -1)
        dH = (H[1:] - H[:-1])[k, r, c]
        mid = (qz[1:] + qz[:-1])/2
        X = np.zeros((len(k), 3*KAPPA_DEGREE))
        for (dy, dx), o in NEIGHBOURS:
            m = (lam[r, c] + lam[r + dy, c + dx])/2
            exchange = m*(mid[k, r + dy, c + dx] - mid[k, r, c])/S
            charge = (mid[k, r + dy, c + dx] + mid[k, r, c])/2/S
            for n in range(KAPPA_DEGREE):
                X[:, KAPPA_DEGREE*o + n] += exchange*charge**n
        f = self.fill(tag)
        source = np.pad(lam[None]*f, ((0, 0), (SPILL_ROWS, SPILL_ROWS),
                                      (SPILL_COLUMNS, SPILL_COLUMNS)))
        B = np.stack([source[k, r - dy + SPILL_ROWS, c - dx + SPILL_COLUMNS]
                      for dy, dx in SPILL], -1)
        local = self.index[r*self.shape[1] + c]
        return dict(y=y, w=1/var, dP=dP, dH=dH, X=X, B=B, local=local, k=k, r=r, c=c,
                    n_groups=n_groups)


def solve(problem, tags, lam, glob_fixed=None, own_g=True, kappa=True, spill=True):
    """Joint weighted least squares. lam: dict of (rows, columns) current rates per tag.
    glob_fixed: dict(a, kappa, c) to fix the globals (then only lambda, z are fitted)."""
    n_pix = len(problem.pixels)
    n_k = 3*KAPPA_DEGREE if kappa else 0
    n_c = len(SPILL) if spill else 0
    n_a = 2*n_pix if (own_g and glob_fixed is None) else 0
    n_b = len(KNEE_KNOTS) if (own_g and glob_fixed is None) else 0
    n_glob = (n_k + n_c if glob_fixed is None else 0) + n_a + n_b
    eqs = [problem.equations(t, lam[t], own_g) for t in tags]
    rows, cols, vals, ys, ws = [], [], [], [], []
    offset = 0
    n_local = 2*n_pix*len(tags)
    for i, e in enumerate(eqs):
        n = len(e['y'])
        eq = offset + np.arange(n)
        y = e['y'].copy()
        if glob_fixed is not None:
            if own_g:
                y += (e['dP']*glob_fixed['a'][e['local']]).sum(1) + e['dH'] @ glob_fixed['beta']
            if kappa:
                y -= e['X'] @ glob_fixed['kappa']
            if spill:
                y -= e['B'] @ glob_fixed['c']
        else:
            if n_k:
                rows.append(np.repeat(eq, n_k)), cols.append(np.tile(np.arange(n_k), n))
                vals.append(e['X'].ravel())
            if n_c:
                rows.append(np.repeat(eq, n_c))
                cols.append(np.tile(n_k + np.arange(n_c), n))
                vals.append(e['B'].ravel())
            if n_a:
                rows.append(np.repeat(eq, 2))
                cols.append((n_k + n_c + 2*e['local'][:, None] + np.arange(2)).ravel())
                vals.append(-e['dP'].ravel())
                rows.append(np.repeat(eq, n_b))
                cols.append(np.tile(n_k + n_c + n_a + np.arange(n_b), n))
                vals.append(-e['dH'].ravel())
        lam_col = n_glob + i*n_pix + e['local']
        z_col = n_glob + (len(tags) + i)*n_pix + e['local']
        first = e['k'] == 0
        rows += [eq, eq[first]]
        cols += [lam_col, z_col[first]]
        vals += [np.ones(n), np.ones(first.sum())]
        ys.append(y)
        ws.append(e['w'])
        offset += n
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(offset, n_glob + n_local))
    y, w = np.concatenate(ys), np.concatenate(ws)
    prior = np.zeros(n_glob + n_local)
    prior[n_k:n_k + n_c] = 1e-6                    # offsets no source reaches: c = 0
    prior[n_k + n_c + n_a:n_glob] = 1e-6           # knee knots no pixel reaches: beta = 0
    prior[n_k + n_c:n_k + n_c + n_a] = 1/SIGMA_A**2 if n_a else 0
    prior[n_glob + len(tags)*n_pix:] = 1/SIGMA_Z**2
    prior[n_glob:n_glob + len(tags)*n_pix] = 1e-12
    free = np.ones(n_glob + n_local, bool)
    for _ in range(30):                                   # active set for c >= 0
        Af = A[:, free]
        N = (Af.T @ sp.diags(w) @ Af + sp.diags(prior[free])).tocsc()
        theta = np.zeros(n_glob + n_local)
        theta[free] = spl.spsolve(N, Af.T @ (w*y))
        c_part = theta[n_k:n_k + n_c] if (glob_fixed is None and n_c) else np.zeros(0)
        negative = np.flatnonzero(free[n_k:n_k + n_c] & (c_part < 0)) if len(c_part) else []
        if len(negative) == 0:
            break
        free[n_k + negative] = False
    res = y - A @ theta
    out = dict(chi2=float((w*res**2).sum()), n_eq=int(offset),
               n_par=int(free.sum()), tags=list(tags))
    if glob_fixed is None:
        out['kappa'] = theta[:n_k] if n_k else np.zeros(0)
        out['c'] = theta[n_k:n_k + n_c] if n_c else np.zeros(0)
        out['a'] = (theta[n_k + n_c:n_k + n_c + n_a].reshape(n_pix, 2) if n_a
                    else np.zeros((n_pix, 2)))
        out['beta'] = theta[n_k + n_c + n_a:n_glob] if n_b else np.zeros(len(KNEE_KNOTS))
    else:
        out.update({key: glob_fixed[key] for key in ('a', 'beta', 'kappa', 'c')})
    nr, nc = problem.shape
    out['lam'], out['z'] = {}, {}
    for i, t in enumerate(tags):
        for key, base in (('lam', n_glob + i*n_pix), ('z', n_glob + (len(tags) + i)*n_pix)):
            m = np.zeros(nr*nc)
            m[problem.pixels] = theta[base:base + n_pix]
            out[key][t] = m.reshape(nr, nc)
    # chi2 per dataset
    out['chi2_per_tag'], offset = {}, 0
    for t, e in zip(tags, eqs):
        n = len(e['y'])
        out['chi2_per_tag'][t] = dict(chi2=float((w[offset:offset + n]*res[offset:offset + n]**2)
                                                 .sum()), n_eq=n)
        offset += n
    return out


def iterate(problem, tags, lam0, **kw):
    lam = {t: lam0[t].copy() for t in tags}
    for _ in range(ITERATIONS):
        out = solve(problem, tags, lam, **kw)
        for t in tags:
            fresh = out['lam'][t]
            lam[t] = np.where(problem.use, fresh, lam[t])
    return out


def initial_rates(problem):
    """Largest CRDS-linearised increment below full well (a pixel's linear rate, first guess)."""
    lam = {}
    for t, q in problem.crds.items():
        x = problem.ramps[t]
        inc = np.diff(np.concatenate([np.zeros((1,) + q.shape[1:]), q]), axis=0)
        lam[t] = np.max(np.where(x < problem.full - FULL_MARGIN, inc, 0), axis=0)
        lam[t] = np.where(lam[t] > 0, lam[t], inc[0])
    return lam


def main():
    directory, prefix = sys.argv[1:3]
    t0 = time.time()
    ramps, counts, bad = load(directory)
    nr, nc = ramps['kepler51'].shape[1:]
    # full well: plateaus of the bright datasets (median elsewhere)
    plateaus = []
    for t in ('wasp39', 'hats72', 'ph2'):
        x = ramps[t]
        inc = np.diff(np.concatenate([np.zeros((1, nr, nc)), x]), axis=0)
        plateaus.append(np.where((inc[-1] < 0.2*inc[0]) & (x[-1] > 45e3), x[-1], np.nan))
    full_map = np.nanmedian(np.stack(plateaus), axis=0)
    plateau = np.isfinite(full_map)
    full = np.where(plateau, full_map, np.median(full_map[plateau]))
    top = 1.02*max(ramps[t].max() for t in TAGS)
    lin = fits.getdata(CRDS/'jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)
    r0, c0 = ROWS[0] - 1, COLS[0] - 1
    lin = lin[:, 959 - 895 + r0:959 - 895 + r0 + nr, 1024 + c0:1024 + c0 + nc]
    problem = Problem(ramps, counts, bad, full, top, lin)
    lam0 = initial_rates(problem)
    print(f'{len(problem.pixels)} pixels; full well {plateau.sum()} plateaus, median '
          f'{np.median(full_map[plateau]):.0f}; integrations {counts}; {time.time() - t0:.0f} s',
          flush=True)
    results = dict(settings=dict(S=S, FLOOR=FLOOR, SIGMA_A=SIGMA_A, SIGMA_Z=SIGMA_Z,
                                 FULL_MARGIN=FULL_MARGIN, KAPPA_DEGREE=KAPPA_DEGREE,
                                 SPILL=SPILL, ITERATIONS=ITERATIONS, top=top,
                                 KNEE_KNOTS=KNEE_KNOTS.tolist()))
    arrays = dict(full=full, bad=bad, use=problem.use)

    def report(name, out):
        per = {t: dict(v, chi2_dof=v['chi2']/max(v['n_eq'], 1))
               for t, v in out['chi2_per_tag'].items()}
        entry = dict(chi2=out['chi2'], n_eq=out['n_eq'], n_par=out['n_par'], per_tag=per,
                     beta=np.asarray(out['beta']).tolist(),
                     kappa=np.asarray(out['kappa']).tolist(), c=np.asarray(out['c']).tolist(),
                     eta=float(np.sum(out['c'])))
        results[name] = entry
        print(f'{name}: chi2/n_eq ' + ', '.join(f"{t} {v['chi2_dof']:.2f}"
                                               for t, v in per.items())
              + f"; eta {entry['eta']:.3f}; {time.time() - t0:.0f} s", flush=True)
        return entry

    # (1) all five together, and the variants without exchange / blooming
    variants = {'full': {}, 'no blooming': dict(spill=False), 'no exchange': dict(kappa=False),
                'g only': dict(kappa=False, spill=False)}
    fits_all = {}
    for name, kw in variants.items():
        fits_all[name] = iterate(problem, TAGS, lam0, **kw)
        report(f'all five, {name}', fits_all[name])
    a_map = np.zeros((nr*nc, 3))                  # a_2, a_3, a_4
    a3, a4 = fits_all['full']['a'].T
    a_map[problem.pixels] = np.stack([(9*a3 - 16*a4)/4, a3, a4], -1)
    arrays['a_all'] = a_map.reshape(nr, nc, 3)
    for t in TAGS:
        arrays[f'lam_all_{t}'] = fits_all['full']['lam'][t]
    # (2) held out
    for held in TAGS:
        train = [t for t in TAGS if t != held]
        for name, kw in (('full', {}), ('g only', dict(kappa=False, spill=False))):
            model = iterate(problem, train, lam0, **kw)
            out = iterate(problem, [held], lam0, glob_fixed=model, **kw)
            report(f'held out {held}, trained on the others, {name}', out)
        report(f'held out {held}, CRDS linearity',
               iterate(problem, [held], lam0, own_g=False, kappa=False, spill=False))
        report(f'held out {held}, g fitted to it alone',
               iterate(problem, [held], lam0, kappa=False, spill=False))
    # (3) WASP-39 b depths
    spec = np.load(RUNS/'prism/spec_trunccrds_seg001.npz')
    wl = np.full(nc, np.nan)
    for j in range(nc):
        i = np.nonzero(spec['x'] == j + c0)[0]
        if len(i):
            wl[j] = spec['wavelengths'][i[0]]
    soss = {o: np.load(RUNS/f'soss/spectrum_self_ld_order{o}.npz') for o in (1, 2)}
    soss_depth = {round(e, 2): d for o in (2, 1) for e, d in zip(soss[o]['edges'][:-1],
                                                                 soss[o]['depth'])}
    depth_rows = slice(10 - r0, 21 - r0)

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
                    li_s, lo_s = li[depth_rows][:, m].sum(), lo[depth_rows][:, m].sum()
                    diffs.append(1e6*((1 - li_s/lo_s) - soss_depth[e]))
            d = np.array(diffs)
            out[f'{lo_b}-{hi_b}'] = dict(n=len(d), mean=float(d.mean()), rms=float(d.std()))
        return out

    states = list(STATES)
    for name, train, kw in (('trained on the other four, full',
                             [t for t in TAGS if t != 'wasp39'], {}),
                            ('trained on all five, full', list(TAGS), {}),
                            ('trained on all five, g only', list(TAGS),
                             dict(kappa=False, spill=False))):
        model = iterate(problem, train, lam0, **kw)
        out = iterate(problem, states, lam0, glob_fixed=model, **kw)
        entry = report(f'WASP-39 b in/out, {name}', out)
        # pixels left out of the equations (bad or near bad) have no lambda: take CRDS values
        li, lo = out['lam']['wasp39_in'], out['lam']['wasp39_out']
        entry['bins_minus_soss'] = bins(li, lo)
        arrays[f'lam_in {name}'], arrays[f'lam_out {name}'] = li, lo
        print('  bins - SOSS', entry['bins_minus_soss'], flush=True)
    # group-cut baseline: CRDS linearity, groups kept by wasp39_truncation.py, no migration
    kept = np.load(RUNS/'prism/trunc_groups.npy')[r0:r0 + nr, c0:c0 + nc].astype(int)
    lam_cut = {}
    for s in states:
        q = problem.crds[s]
        t = np.arange(1, q.shape[0] + 1)[:, None, None]          # zero fixed: q_k = b (k + 1)
        k_used = t <= np.maximum(kept, 1)[None]
        lam_cut[s] = (np.where(k_used, q*t, 0).sum(0)/np.where(k_used, t**2, 0).sum(0))
    entry = dict(bins_minus_soss=bins(lam_cut['wasp39_in'], lam_cut['wasp39_out']))
    results['WASP-39 b in/out, CRDS linearity, group cut'] = entry
    print('WASP-39 b group cut (CRDS): bins - SOSS', entry['bins_minus_soss'], flush=True)
    arrays['lam_in cut'], arrays['lam_out cut'] = lam_cut['wasp39_in'], lam_cut['wasp39_out']
    arrays['wavelength'] = wl
    json.dump(results, open(f'{prefix}.json', 'w'), indent=1)
    np.savez_compressed(f'{prefix}.npz', **arrays)
    print(f'saved {prefix}; {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
