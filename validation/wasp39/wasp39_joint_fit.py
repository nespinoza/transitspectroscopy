"""Self non-linearity from all integrations at once vs from the mean ramp (PRISM, per pixel).

The correction g(x) = x + sum_{j=2..d} a_j P_j(x), P_j(x) = (T/2)(T_j(u) - T_j(-1)),
u = 2x/T - 1 (g(0) = 0), makes the ramps straight in time. Calibrations of a pixel, from its
groups kept (wasp39_truncation.py; or fewer, to test pixels with 5 groups):

- 'mean, zero fixed': the mean ramp over the integrations, g(mean x_k) = b (k + 1): the ramp
  starts from zero counts one group before group 0 (the reset; the linearised 5-group ramps of
  bright pixels cross zero at -0.99 +- 0.01 groups);
- 'joint, zero fixed': every integration i, g(x_ik) = b_i (k + 1), one rate per integration and
  one g for all (the integrations differ in flux: transit, long-term trends, which spreads the
  counts sampled);
- 'joint, zero free': g(x_ik) = z + b_i (k + 1), z common to all integrations (only the spread
  in flux constrains g).

All are linear in (a, b_i, z); the b_i are profiled out analytically. Weights: read noise,
Poisson noise accumulated along the ramp, and reset (kTC) noise common to the groups of an
integration (zero fixed). Integrations with a cosmic ray (any group > 6 robust sigma from its
light-curve-scaled median) are left out. The rates used for transit depths are those of the
corrected groups with a free intercept per integration (the reset noise does not enter), and
the depth of a pixel is 1 - median(in transit)/median(out of transit).

Data: raw groups minus the superbias, minus the median of the background rows (0-4, 27-31)
per integration, group and column (bias and 1/f).
  python wasp39_joint_fit.py <cube.npy (made if absent)> <out.json> [read noise DN] [gain]
"""
import sys, json
from pathlib import Path
import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUNS = REPO/'validation/runs/wasp39/prism'
DATA = REPO/'validation/data/wasp39_prism/jw01366004001_04101_00001-seg00{}_nrs1_uncal.fits'
CRDS = Path.home()/'crds_cache/references/jwst/nirspec'
ROWS, COLS = slice(9, 22), slice(40, 206)
cube_file, out_json = Path(sys.argv[1]), sys.argv[2]
READ = float(sys.argv[3]) if len(sys.argv) > 3 else 7.0
GAIN = float(sys.argv[4]) if len(sys.argv) > 4 else 1.41
TOP_FACTOR, NSIGMA = 1.02, 6.


def make_cube():
    superbias = fits.getdata(CRDS/'jwst_nirspec_superbias_0299.fits', 'SCI').astype(np.float32)
    parts = []
    for s in '1234':
        with fits.open(str(DATA).format(s)) as h:
            raw = np.asarray(h['SCI'].section[:, :, :, COLS], dtype=np.float32)
        raw -= superbias[None, None, :, COLS]
        background = np.concatenate([raw[:, :, 0:5], raw[:, :, 27:32]], axis=2)
        raw -= np.median(background, axis=2, keepdims=True)
        parts.append(raw[:, :, ROWS])
        print(f'segment {s}: {len(raw)} integrations', flush=True)
    cube = np.concatenate(parts)
    np.save(cube_file, cube)
    return cube


cube = np.load(cube_file, mmap_mode='r') if cube_file.exists() else make_cube()
nints, ngroups = cube.shape[:2]
kept_map = np.load(RUNS/'trunc_groups.npy')[ROWS, COLS]
segments = np.cumsum([0, 5400, 5400, 5350, 5350])
inside = np.arange(segments[2] + 500, segments[2] + 3500)
outside = np.r_[segments[0] + 1000:segments[1], segments[3] + 1000:segments[4]]
# Light curve (columns of the cube, all groups 1 - 0) to scale the medians for the outliers:
white = np.sum(cube[:, 1] - cube[:, 0], axis=(1, 2))
white = white/np.median(white)


def basis(x, top, degree):
    u = 2*x/top - 1
    return np.stack([top/2*(np.cos(j*np.arccos(np.clip(u, -1, 1))) - (-1.)**j)
                     for j in range(2, degree + 1)], -1)


def covariance(level, k, zero_fixed, reset):
    charge = np.maximum(level[:k], 0.)
    c = READ**2*np.eye(k) + np.minimum(charge[:, None], charge[None, :])/GAIN
    return c + (reset**2 if zero_fixed else 0.)*np.ones((k, k))


def good_integrations(x):
    """Integrations without an outlier group (scaled by the white light)."""
    expected = np.median(x/white[:, None], axis=0)[None]*white[:, None]
    residual = x - expected
    scatter = 1.4826*np.median(np.abs(residual - np.median(residual, 0)), 0)
    return np.all(np.abs(residual) < NSIGMA*np.maximum(scatter, 1e-3), axis=1)


def fit(x, degree, method, reset):
    """Coefficients a (and z), their errors and chi2/dof; x: (integration, group) kept."""
    n, k = x.shape
    level = np.median(x, 0)
    top = TOP_FACTOR*level.max()
    tau = np.arange(1, k + 1, dtype=float)
    zero_fixed = method != 'joint, zero free'
    if method == 'mean, zero fixed':
        x = x.mean(0, keepdims=True)
        weight = np.linalg.inv(covariance(level, k, True, reset)/n)
    else:
        weight = np.linalg.inv(covariance(level, k, zero_fixed, reset))
    wt = weight @ tau
    projection = weight - np.outer(wt, wt)/(tau @ wt)
    design = basis(x, top, degree)                                # (n, k, terms)
    if not zero_fixed:
        design = np.concatenate([design, -np.ones(x.shape + (1,))], -1)
    normal = np.einsum('ikp,kl,ilq->pq', design, projection, design)
    vector = np.einsum('ikp,kl,il->p', design, projection, x)
    nterms = design.shape[-1]
    dof = x.shape[0]*(k - 1) - nterms
    if dof < 0 or np.linalg.matrix_rank(normal) < nterms:
        return None
    if dof == 0:  # exactly determined (mean ramp): solve the equations themselves
        a = np.linalg.lstsq(np.einsum('kl,ilp->kp', projection, design),
                            -np.einsum('kl,il->k', projection, x), rcond=None)[0]
        return dict(a=a, error=np.full(nterms, np.nan), chi2_dof=np.nan, top=top)
    a = -np.linalg.solve(normal, vector)
    y = x + design @ a
    chi2 = np.einsum('ik,kl,il->', y, projection, y)
    error = np.sqrt(np.diag(np.linalg.inv(normal))*max(chi2/dof, 1.))
    return dict(a=a, error=error, chi2_dof=chi2/dof, top=top)


def depth(x, result, degree):
    """Transit depth of the pixel from its corrected groups (free intercept per integration)."""
    k = x.shape[1]
    g = x if result is None else x + basis(x, result['top'], degree) @ result['a'][:degree - 1]
    t = np.arange(k) - (k - 1)/2
    rate = g @ t/np.sum(t**2)
    return 1 - np.median(rate[inside])/np.median(rate[outside])


def reset_noise():
    """kTC: variance of group 0 beyond read and Poisson noise, in faint pixels."""
    level = np.median(cube[outside, :2], axis=0)
    faint = (level[1] - level[0] > 20) & (level[1] - level[0] < 300)
    x0 = cube[outside, 0][:, faint]
    d = cube[outside, 1][:, faint] - x0
    read2 = np.median(np.var(d, 0) - np.maximum(np.median(d, 0), 0)/GAIN)/2
    reset2 = np.median(np.var(x0, 0) - read2 - np.maximum(np.median(x0, 0), 0)/GAIN)
    return np.sqrt(max(read2, 0.)), np.sqrt(max(reset2, 0.))


def main():
    read, reset = reset_noise()
    print(f'faint pixels: read noise {read:.1f} DN, reset noise {reset:.1f} DN', flush=True)
    methods = ('mean, zero fixed', 'joint, zero fixed', 'joint, zero free')
    results = {'read_noise_measured': read, 'reset_noise': reset, 'tests': {}}
    # 1. Pixels with all 5 groups, cut to 2 or 3: depths against their full 5-group depth.
    level = np.median(cube[outside], axis=0)                       # (group, row, column)
    rows, cols = np.nonzero((kept_map == 5) & (level[4] > 15000))
    print(f'test 1: {len(rows)} pixels with 5 groups and > 15 kDN', flush=True)
    table = {}
    for r, c in zip(rows, cols):
        x_all = np.asarray(cube[:, :, r, c], dtype=float)
        good = good_integrations(x_all)
        ref = fit(x_all[good], 3, 'joint, zero fixed', reset)
        truth = depth(x_all, ref, 3)
        for k in (2, 3):
            x = x_all[:, :k]
            for method in methods:
                for degree in (2, 3, 4):
                    res = fit(x[good], degree, method, reset)
                    if res is None:
                        continue
                    key = f'{k} groups | {method} | degree {degree}'
                    table.setdefault(key, []).append(
                        (1e6*(depth(x, res, degree) - truth), res['chi2_dof'],
                         res['error'][0]/max(abs(res['a'][0]), 1e-12)))
            table.setdefault(f'{k} groups | none (raw) | -', []).append(
                (1e6*(depth(x, None, 0) - truth), np.nan, np.nan))
    print('\ntest 1: depth from k groups minus depth from 5 groups (ppm), per pixel')
    for key, values in table.items():
        v = np.array(values)
        results['tests'][f'test 1 | {key}'] = dict(
            pixels=len(v), median=float(np.median(v[:, 0])), rms=float(np.std(v[:, 0])),
            chi2_dof=float(np.nanmedian(v[:, 1])))
        print(f'  {key:45s}: median {np.median(v[:, 0]):+7.0f}, rms {np.std(v[:, 0]):6.0f}'
              f', chi2/dof {np.nanmedian(v[:, 1]):7.2f}')
    # 2. The cut pixels of columns 88-126 (2 groups): depth per row and of the column sum.
    print('\ntest 2: columns 88-126 (2 groups kept), rows 11-19')
    c0, c1 = 88 - COLS.start, 127 - COLS.start
    for method, degree in [('none (raw)', 0)] + [(m, d) for m in methods for d in (2, 3, 4)]:
        rates_in, rates_out = np.zeros((13, c1 - c0)), np.zeros((13, c1 - c0))
        ok = True
        for r in range(13):
            for j, c in enumerate(range(c0, c1)):
                k = kept_map[r, c]
                x = np.asarray(cube[:, :k, r, c], dtype=float)
                res = None
                if degree:
                    res = fit(x[good_integrations(x)], degree, method, reset)
                    if res is None:
                        ok = False
                        break
                g = x if res is None else x + basis(x, res['top'], degree) @ res['a'][:degree - 1]
                t = np.arange(k) - (k - 1)/2
                rate = g @ t/np.sum(t**2)
                rates_in[r, j], rates_out[r, j] = np.median(rate[inside]), np.median(rate[outside])
            if not ok:
                break
        if not ok:
            continue
        by_row = 1e6*(1 - rates_in.sum(1)/rates_out.sum(1))
        column = 1e6*(1 - rates_in.sum()/rates_out.sum())
        name = f'{method} | degree {degree}' if degree else method
        results['tests'][f'test 2 | {name}'] = dict(column_sum=float(column),
                                                     by_row=by_row.tolist())
        print(f'  {name:32s}: column sum {column:6.0f}; rows 13-17 '
              + ' '.join(f'{v:6.0f}' for v in by_row[4:9]))
    with open(out_json, 'w') as f:
        json.dump(results, f, indent=1, default=float)


main()
