"""Transmission spectrum of WASP-39 b from stage 2 spectra (wasp39_stage2.py outputs).

Orbital parameters fixed to Carter, May et al. 2024 (arXiv:2407.13893, Table 1): P =
4.0552842 d, a/R* = 11.390, i = 87.7369 deg, e = 0, and the mid-transit time of the mode.
Every light curve (white, and each wavelength bin) is fitted for Rp/R*, quadratic limb
darkening (q1, q2 free in [0, 1], Kipping 2013; the paper fixed them to ExoTiC-LD values,
not available here) and a linear baseline in time, by least squares; errors are linearised
and scaled by the residual scatter and the time-averaging beta factor. Two variants of the
same mode can also be differenced on their light-curve ratio (paired; see --reference).
  python wasp39_spectrum.py <mode: prism|soss> <out.npz> <spec.npz> [...] --edges e0,e1,...
      [--skip N] [--drop i,j,...] [--reference <spec.npz> ...] [--ld <spectrum.npz>]
      [--baseline linear|quadratic|settling]
--baseline settling adds an exponential A exp(-t/tau) to the line (tau fitted to the white light and
kept for the bins, A free in each); quadratic adds a parabola instead. Default: linear.
--drop leaves out single integrations (counted after --skip).
With --ld, q1 and q2 of every bin are fixed to those of another output of this script (e.g. a
fit with wider bins), interpolated linearly in wavelength; only Rp/R* and the baseline are fitted
(the white light keeps them free).
Columns whose spectra have non-finite values in more than 1% of the integrations are left
out of the bins.
"""
import sys
import numpy as np
import batman
from scipy.optimize import minimize

PERIOD, A_RS, INC = 4.0552842, 11.390, 87.7369
T0 = {'prism': 2459771.335647, 'soss': 2459787.5567843}


def arguments():
    args, options, key = [], {}, None
    for a in sys.argv[1:]:
        if a.startswith('--'):
            key = a[2:]
            options[key] = []
        elif key is None:
            args.append(a)
        else:
            options[key].append(a)
    return args, options


def load(files, skip):
    data = [np.load(f) for f in files]
    times = np.concatenate([d['times'] for d in data])
    spectra = np.concatenate([d['spectra'] for d in data])
    return times[skip:], spectra[skip:], data[0]['wavelengths']


def transit(times, mode, rp, q1, q2):
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w = T0[mode], PERIOD, rp, A_RS, INC, 0., 90.
    p.limb_dark = 'quadratic'
    p.u = [2*np.sqrt(q1)*q2, np.sqrt(q1)*(1 - 2*q2)]
    return batman.TransitModel(p, times).light_curve(p)


def beta(residuals, sizes=(10, 30, 100, 300)):
    sigma, values = np.std(residuals), []
    for n in sizes:
        m = len(residuals)//n
        if m < 5:
            continue
        binned = residuals[:m*n].reshape(m, n).mean(1)
        values.append(np.std(binned)/(sigma/np.sqrt(n)*np.sqrt(m/(m - 1))))
    return max(1., np.mean(values)) if values else 1.


def baseline_terms(x, times, kind='linear', tau=None):
    """Columns of the baseline: 1, x, and x^2 or exp(-t/tau) (t from the first time, tau in days)."""
    terms = [np.ones_like(x), x]
    if kind == 'quadratic':
        terms.append(x**2)
    elif kind == 'settling':
        terms.append(np.exp(-(times - times[0])/tau))
    elif kind != 'linear':
        raise ValueError(f'unknown baseline {kind!r}')
    return np.stack(terms, 1)


def fit_tau(flux, times, mode, x, rp, q1, q2, taus=np.geomspace(0.005, 0.2, 60)):
    """Settling timescale (days) of the white light: transit shape and tau fitted together."""
    def cost(p):
        if not (0 < p[0] < 0.3 and 0 < p[1] < 1 and 0 < p[2] < 1 and np.log(taus[0]) < p[3] < np.log(taus[-1])):
            return 1e10
        shape = transit(times, mode, *p[:3])
        design = baseline_terms(x, times, 'settling', np.exp(p[3]))*shape[:, None]
        return np.sum((flux - design @ np.linalg.lstsq(design, flux, rcond=None)[0])**2)
    grid = [cost((rp, q1, q2, np.log(tau))) for tau in taus]
    best = minimize(cost, (rp, q1, q2, np.log(taus[int(np.argmin(grid))])), method='Nelder-Mead',
                    options=dict(maxiter=4000, xatol=1e-6, fatol=1e-14))
    return np.exp(best.x[3])


def fit(flux, times, mode, x, start=(0.145, 0.3, 0.3), fixed_ld=None, design=None):
    """Rp/R*, q1, q2 and a baseline (columns of ``design``; default a line); returns rp, its error, q1, q2, rms, residuals.

    With ``fixed_ld`` (q1, q2), only Rp/R* and the baseline are fitted.
    """
    if design is None:
        design = baseline_terms(x, times)
    if fixed_ld is not None:
        return fit_fixed(flux, times, mode, x, start[0], fixed_ld, design)

    def residuals(p):
        rp, q1, q2 = p
        if not (0 < q1 < 1 and 0 < q2 < 1 and 0 < rp < 0.3):
            return None
        shape = transit(times, mode, rp, q1, q2)
        coefficients = np.linalg.lstsq(design*shape[:, None], flux, rcond=None)[0]
        return flux - (design @ coefficients)*shape

    def cost(p):
        r = residuals(p)
        return 1e10 if r is None else np.sum(r**2)
    best = min((minimize(cost, s, method='Nelder-Mead',
                         options=dict(maxiter=4000, xatol=1e-7, fatol=1e-14))
                for s in (start, (start[0], 0.1, 0.4), (start[0], 0.6, 0.2))),
               key=lambda r: r.fun)
    rp, q1, q2 = best.x
    r = residuals(best.x)
    # Linearised errors (rp, q1, q2 and the baseline):
    shape = transit(times, mode, rp, q1, q2)
    baseline = flux - r
    columns = [baseline]
    for j, step in enumerate((1e-5, 1e-4, 1e-4)):
        p = np.array(best.x, float)
        p[j] = min(p[j] + step, 0.9999) if j else p[j] + step
        columns.append((transit(times, mode, *p) - shape)/step*baseline/shape)
    jac = np.column_stack(columns[1:] + [design*shape[:, None]])
    with np.errstate(all='ignore'):
        covariance = np.linalg.pinv(jac.T @ jac)*np.var(r)
    return rp, np.sqrt(covariance[0, 0])*beta(r), q1, q2, np.std(r), r


def fit_fixed(flux, times, mode, x, rp0, ld, design):
    """`fit` with q1, q2 fixed: Rp/R* by a bounded 1-D search, linearised error."""
    from scipy.optimize import minimize_scalar
    q1, q2 = ld

    def residuals(rp):
        shape = transit(times, mode, rp, q1, q2)
        coefficients = np.linalg.lstsq(design*shape[:, None], flux, rcond=None)[0]
        return flux - (design @ coefficients)*shape
    best = minimize_scalar(lambda rp: np.sum(residuals(rp)**2), bounds=(0.5*rp0, 1.5*rp0),
                           method='bounded', options=dict(xatol=1e-8))
    rp = best.x
    r = residuals(rp)
    shape = transit(times, mode, rp, q1, q2)
    baseline = (flux - r)/shape
    derivative = (transit(times, mode, rp + 1e-5, q1, q2) - shape)/1e-5*baseline
    jac = np.column_stack([derivative, design*shape[:, None]])
    covariance = np.linalg.pinv(jac.T @ jac)*np.var(r)
    return rp, np.sqrt(covariance[0, 0])*beta(r), q1, q2, np.std(r), r


def difference(flux, reference, times, mode, x, rp, q1, q2):
    """Depth difference (flux minus reference) from their ratio, with the reference's shape."""
    ratio = flux/reference
    ratio = ratio/np.median(ratio)
    shape = transit(times, mode, rp, q1, q2)
    d_shape = (transit(times, mode, np.sqrt(rp**2 + 1e-5), q1, q2) - shape)/1e-5/shape
    design = np.column_stack([np.ones_like(x), x, d_shape])
    coefficients = np.linalg.lstsq(design, ratio, rcond=None)[0]
    r = ratio - design @ coefficients
    covariance = np.linalg.inv(design.T @ design)*np.var(r)
    return coefficients[-1], np.sqrt(covariance[-1, -1])*beta(r)


def bin_fluxes(spectra, wavelengths, edges):
    good = np.isfinite(wavelengths) & (np.mean(~np.isfinite(spectra), 0) < 0.01)
    fluxes, centres, columns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        use = good & (wavelengths >= lo) & (wavelengths < hi)
        if use.sum() == 0:
            fluxes.append(None)
            centres.append(np.nan)
            columns.append(0)
            continue
        f = np.nansum(spectra[:, use], 1)
        fluxes.append(f/np.median(f))
        centres.append(np.mean(wavelengths[use]))
        columns.append(int(use.sum()))
    return fluxes, np.array(centres), np.array(columns), good


args, options = arguments()
mode, out, files = args[0], args[1], args[2:]
edges = np.array([float(e) for e in options['edges'][0].split(',')])
skip = int(options.get('skip', ['0'])[0])
times, spectra, wavelengths = load(files, skip)
if 'drop' in options:
    kept = np.setdiff1d(np.arange(len(times)), [int(i) for i in options['drop'][0].split(',')])
    times, spectra = times[kept], spectra[kept]
x = (times - times.mean())/(times.max() - times.min())
fluxes, centres, ncolumns, good = bin_fluxes(spectra, wavelengths, edges)
white = np.nansum(spectra[:, good & (wavelengths >= edges[0]) & (wavelengths < edges[-1])], 1)
white = white/np.median(white)
kind = options.get('baseline', ['linear'])[0]
tau, design = None, None
rp_w, e_w, q1_w, q2_w, rms_w, res_w = fit(white, times, mode, x)
if kind != 'linear':
    if kind == 'settling':
        tau = fit_tau(white, times, mode, x, rp_w, q1_w, q2_w)
        print(f'settling timescale {24*tau:.2f} h (its uncertainty is not in the depth errors)')
    design = baseline_terms(x, times, kind, tau)
    rp_w, e_w, q1_w, q2_w, rms_w, res_w = fit(white, times, mode, x, (rp_w, q1_w, q2_w), design=design)
print(f'{mode} {files[0]}...: {len(times)} integrations; white Rp/R* {rp_w:.5f} +- {e_w:.5f}, '
      f'depth {1e6*rp_w**2:.0f} +- {2e6*rp_w*e_w:.0f} ppm, q1 {q1_w:.3f} q2 {q2_w:.3f}, '
      f'rms {1e6*rms_w:.0f} ppm', flush=True)
results = dict(edges=edges, centres=centres, ncolumns=ncolumns, white=np.array(
    [rp_w**2, 2*rp_w*e_w, q1_w, q2_w, rms_w]), white_residuals=res_w, times=times, baseline=np.array(kind),
    tau=np.array(np.nan if tau is None else tau))
depth, error, q1s, q2s, rms = [], [], [], [], []
fixed = [None]*len(fluxes)
if 'ld' in options:
    wide = np.load(options['ld'][0])
    ok = np.isfinite(wide['centres']) & np.isfinite(wide['q1'])
    fixed = [(np.interp(c, wide['centres'][ok], wide['q1'][ok]),
              np.interp(c, wide['centres'][ok], wide['q2'][ok])) for c in centres]
    results['ld_source'] = np.array(options['ld'][0])
for f, ld in zip(fluxes, fixed):
    if f is None:
        depth.append(np.nan); error.append(np.nan); q1s.append(np.nan); q2s.append(np.nan)
        rms.append(np.nan)
        continue
    rp, e, q1, q2, s, _ = fit(f, times, mode, x, (rp_w, q1_w, q2_w), ld, design)
    depth.append(rp**2); error.append(2*rp*e); q1s.append(q1); q2s.append(q2); rms.append(s)
results.update(depth=np.array(depth), error=np.array(error), q1=np.array(q1s),
               q2=np.array(q2s), rms=np.array(rms))
print(f'  bins: {np.isfinite(depth).sum()}; median depth error '
      f'{1e6*np.nanmedian(error):.0f} ppm', flush=True)
if 'reference' in options:
    t_r, s_r, w_r = load(options['reference'], skip)
    if 'drop' in options:
        t_r, s_r = t_r[kept], s_r[kept]
    assert np.allclose(t_r, times) and np.allclose(w_r, wavelengths, equal_nan=True)
    f_r, _, _, _ = bin_fluxes(s_r, wavelengths, edges)
    diff, differr = [], []
    for f, fr, rp, q1, q2 in zip(fluxes, f_r, np.sqrt(results['depth']), q1s, q2s):
        if f is None or fr is None:
            diff.append(np.nan); differr.append(np.nan)
            continue
        d, e = difference(f, fr, times, mode, x, rp, q1, q2)
        diff.append(d); differr.append(e)
    w_ref = np.nansum(s_r[:, good & (wavelengths >= edges[0]) & (wavelengths < edges[-1])], 1)
    wd = difference(white, w_ref/np.median(w_ref), times, mode, x, rp_w, q1_w, q2_w)
    results.update(diff=np.array(diff), differr=np.array(differr), whitediff=np.array(wd))
    print(f'  minus reference: white {1e6*wd[0]:+.1f} +- {1e6*wd[1]:.1f} ppm', flush=True)
np.savez(out, **results)
