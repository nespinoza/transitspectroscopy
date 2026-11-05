"""WASP-39 b transmission spectrum with juliet, PRISM (current column-sum estimator) and SOSS, same model.

Per 0.04 um bin: transit depth free, quadratic limb darkening free (q1, q2), multiplicative
exponential trend, a Matern-like GP on time (celerite, GP_sigma and GP_rho), free jitter added in
quadrature to the formal errors. Period, a/R* and inclination are fixed to the same values for both;
the mid-time comes from each instrument's white-light juliet fit. SOSS passes through the PRISM line
profile in each PRISM bin (light curves, so depths are directly comparable). The PRISM flux change is
divided by the bin's slope factor before fitting.

From validation/:
  python prism_multi/wasp39_juliet.py prepare
  python prism_multi/wasp39_juliet.py fit prism white          (or a bin index)
  python prism_multi/wasp39_juliet.py collect
Output in runs/wasp39/juliet/.
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

for v_ in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[v_] = '1'

import numpy as np  # noqa: E402
from scipy.ndimage import median_filter  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'brainstorm'))

OUT = Path('runs/wasp39/juliet')
PER, A_RS, INC = 4.0552842, 11.390, 87.7369
T0S = dict(prism=2400000.5 + 59770.83560271374, soss=2459787.5567843)
EDGES = np.round(np.arange(0.60, 5.3201, 0.04), 2)
SOSS_R = 'runs/wasp39/soss/'
FWHM = 2.0          # PRISM line profile in columns, as in soss_fine.py
CLIP = 5.0


def clip_mask(y, size=11):
    """Outliers against a running median, in units of the robust scatter."""
    r = y - median_filter(y, size, mode='nearest')
    return np.abs(r) < CLIP*1.4826*np.median(np.abs(r))


def normalise(t, f, t0):
    """Divide by the out-of-transit median."""
    oot = np.abs(t - t0) > 0.09
    return f/np.nanmedian(f[oot])


def prepare_prism():
    import prism_colsum_lc as C
    r = C.run('wasp39', None, directory='runs/prism_multi/means', quiet=True)
    t = r['times'] + (2400000.5 if r['times'][0] < 2.4e6 else 0.)
    wl, flux = r['wl'], r['flux'].astype(float)
    w, ms = r['w'], r['mean_sum']
    nrows = 11
    var = np.full(flux.shape[1], np.nan)
    for j in range(flux.shape[1]):          # variance of one integration's light, then the block mean
        u = np.nonzero(w[:, j])[0]
        if not len(u):
            continue
        c = np.maximum(ms[u, j], 1.)
        cov = np.minimum.outer(c, c)/C.GAIN + nrows*27.9**2
        cov[np.diag_indices(len(u))] += nrows*C.READ_NOISE**2
        var[j] = w[u, j] @ cov @ w[u, j]/int(r['block'])
    good = np.isfinite(wl) & np.isfinite(var) & np.all(np.isfinite(flux), axis=0)
    centres, F, E, kap, nc = [], [], [], [], []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = good & (wl >= lo) & (wl < hi)
        if not m.any():
            continue
        f = flux[:, m].sum(1)
        k = r['resp_a'][m].sum()/r['resp_b'][m].sum()
        y = normalise(t, f, T0S['prism'])
        scale = np.median(f)/np.median(y)
        F.append(1 + (y - 1)/k)
        E.append(np.sqrt(var[m].sum())/scale/k)
        centres.append(0.5*(lo + hi))
        kap.append(k)
        nc.append(int(m.sum()))
    m = (wl > 0.6) & (wl < 5.3) & good
    white = normalise(t, flux[:, m].sum(1), T0S['prism'])
    werr = np.sqrt(var[m].sum())/np.median(flux[:, m].sum(1))
    np.savez(OUT/'lc_prism.npz', t=t, flux=np.array(F), err=np.array(E), centres=centres, kappa=kap,
             ncol=nc, white=white, white_err=werr, cols=r['cols'], wl=wl, col_flux=np.median(flux, 0),
             lo=np.array(centres) - 0.02, hi=np.array(centres) + 0.02)
    print(f'PRISM: {len(t)} blocks, {len(centres)} bins, median formal error {1e6*np.median(E):.0f} ppm')


def prepare_soss():
    z = np.load(OUT/'lc_prism.npz')
    wl_c, col_flux = z['wl'], z['col_flux']
    good_c = np.isfinite(wl_c)
    order = np.argsort(wl_c[good_c])
    per_pix = np.interp(wl_c, wl_c[good_c][order], np.abs(np.gradient(wl_c[good_c][order])))
    o1 = np.load(SOSS_R + 'spec_self_optimal_order1.npz')
    o2 = np.load(SOSS_R + 'spec_self_optimal_order2.npz')
    t = o1['times']
    assert np.allclose(t, o2['times'])
    S, Se, L = [], [], []
    for o, lo, hi in ((o2, 0.60, 0.85), (o1, 0.85, 2.84)):
        wl, sp, er = o['wavelengths'], o['spectra'], o['spectra_err']
        k = np.isfinite(wl) & (np.mean(~np.isfinite(sp), 0) < 0.01) & (wl >= lo) & (wl < hi)
        S.append(np.nan_to_num(sp[:, k]))
        Se.append(np.nan_to_num(er[:, k]))
        L.append(wl[k])
    S, Se, L = np.concatenate(S, 1), np.concatenate(Se, 1), np.concatenate(L)
    dl = np.abs(np.gradient(L))
    F, E, cen = [], [], []
    for lo, hi in zip(z['lo'], z['hi']):
        if lo < 0.6 or hi > 2.84:
            continue
        cols = np.nonzero(good_c & (wl_c >= lo) & (wl_c < hi))[0]
        if not len(cols):
            continue
        kernel = np.zeros_like(L)
        for j in cols:      # line profile of each PRISM column, weighted by its flux
            s = np.hypot(max(FWHM*per_pix[j], 1e-3)/2.355, per_pix[j]/np.sqrt(12))
            kernel += col_flux[j]*np.exp(-0.5*((L - wl_c[j])/s)**2)/s
        # a sum over SOSS pixels: per unit wavelength, kernel times the pixel width
        weight = kernel*dl
        weight = weight/weight.sum()
        f = S @ weight
        e = np.sqrt((Se**2) @ weight**2)
        y = normalise(t, f, T0S['soss'])
        F.append(y)
        E.append(np.median(e)/np.median(f))
        cen.append(0.5*(lo + hi))
    k1 = np.isfinite(o1['wavelengths']) & (np.mean(~np.isfinite(o1['spectra']), 0) < 0.01)
    fw = np.nansum(o1['spectra'][:, k1], 1)
    ew = np.sqrt(np.nansum(o1['spectra_err'][:, k1]**2, 1))
    np.savez(OUT/'lc_soss.npz', t=t, flux=np.array(F), err=np.array(E), centres=cen,
             white=normalise(t, fw, T0S['soss']), white_err=np.median(ew)/np.median(fw),
             lo=np.array(cen) - 0.02, hi=np.array(cen) + 0.02, kappa=np.ones(len(cen)))
    print(f'SOSS: {len(t)} integrations, {len(cen)} bins, median formal error {1e6*np.median(E):.0f} ppm')


def trend(reg, pars):
    """Multiplicative exponential trend in time since the first point."""
    return 1 + pars['rampA_' + INAME]*np.exp(-reg/pars['ramptau_' + INAME])


INAME = 'JW'


def priors(t0, white, u_law=False):
    """Prior dictionary for juliet."""
    p = {
        'P_p1': ('fixed', PER), 'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
        'a_p1': ('fixed', A_RS), 'b_p1': ('fixed', A_RS*np.cos(np.radians(INC))),
        'p_p1': ('uniform', [0.05, 0.25]),
        f'mdilution_{INAME}': ('fixed', 1.), f'mflux_{INAME}': ('normal', [0., 0.01]),
        f'sigma_w_{INAME}': ('loguniform', [1., 1e4]),
        f'GP_sigma_{INAME}': ('loguniform', [1e-6, 1e-2]),  # relative flux here, not ppm
        f'GP_rho_{INAME}': ('loguniform', [1e-3, 0.5]),
        f'rampA_{INAME}': ('uniform', [-0.01, 0.01]),
        f'ramptau_{INAME}': ('loguniform', [3e-3, 0.2]),
    }
    p['t0_p1'] = ('normal', [t0, 0.01]) if white else ('fixed', t0)
    if u_law:    # Coulombe, Roy & Benneke: wide priors on u1, u2, no boundary at weak limb darkening
        p[f'u1_{INAME}'] = p[f'u2_{INAME}'] = ('uniform', [-3., 3.])
    else:        # Kipping (2013)
        p[f'q1_{INAME}'] = p[f'q2_{INAME}'] = ('uniform', [0., 1.])
    return {k: dict(distribution=d, hyperparameters=h) for k, (d, h) in p.items()}


def fit(inst, which, nlive=500, sampler='dynamic_dynesty', tag=''):
    """One light curve; keeps a thinned posterior and a summary, deletes juliet's scratch folder."""
    import juliet
    z = np.load(OUT/f'lc_{inst}.npz')
    t = z['t']
    name = f'{inst}_{which}{tag}'
    done = OUT/f'post_{name}.npz'
    if done.exists():
        return
    if which == 'white':
        y, e, t0 = z['white'], float(z['white_err']), T0S.get(inst, T0S['prism'])
    else:
        i = int(which)
        y, e = z['flux'][i], float(z['err'][i])
        t0 = json.load(open(OUT/f'white_{inst}.json'))['t0']
    keep = np.isfinite(y) & clip_mask(y)
    tt, yy = t[keep], y[keep]
    reg = tt - tt[0]
    folder = OUT/f'tmp_{name}'
    shutil.rmtree(folder, ignore_errors=True)
    t_start = time.time()
    ds = juliet.load(priors=priors(t0, which == 'white', tag.startswith('_u')), t_lc={INAME: tt}, y_lc={INAME: yy},
                     yerr_lc={INAME: np.full(len(tt), e)}, GP_regressors_lc={INAME: reg},
                     non_linear_functions={INAME: dict(function=trend, regressor=reg, multiplicative=True)},
                     out_folder=str(folder), verbose=False)
    res = ds.fit(sampler=sampler, n_live_points=nlive, verbose=False)
    post = res.posteriors['posterior_samples']
    s = {k: np.asarray(v) for k, v in post.items() if isinstance(v, np.ndarray)}
    n = len(s['p_p1'])
    idx = np.random.default_rng(1).choice(n, min(n, 3000), replace=False)
    np.savez(done, **{k: v[idx] for k, v in s.items()}, lnZ=res.posteriors['lnZ'],
             lnZerr=res.posteriors['lnZerr'], nclip=int((~keep).sum()), err=e, elapsed=time.time() - t_start)
    if which == 'white' and not tag:
        json.dump(dict(t0=float(np.median(s['t0_p1'])), t0_err=float(np.std(s['t0_p1']))),
                  open(OUT/f'white_{inst}.json', 'w'))
    shutil.rmtree(folder, ignore_errors=True)
    d = 1e6*s['p_p1']**2
    a_, b_ = ('u1', 'u2') if tag.startswith('_u') else ('q1', 'q2')
    print(f'{name}: depth {np.median(d):.0f} +- {np.std(d):.0f} ppm, {a_} {np.median(s[f"{a_}_{INAME}"]):.2f}, '
          f'{b_} {np.median(s[f"{b_}_{INAME}"]):.2f}, jitter {np.median(s[f"sigma_w_{INAME}"]):.0f}, '
          f'GP {1e6*np.median(s[f"GP_sigma_{INAME}"]):.0f} ppm, rho {np.median(s[f"GP_rho_{INAME}"]):.3f} d, '
          f'formal {1e6*e:.0f}, clipped {(~keep).sum()}, max logL {s["loglike"].max():.1f}, lnZ {res.posteriors["lnZ"]:.1f}, '
          f'{time.time() - t_start:.0f} s', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare_prism()
        prepare_soss()
    elif sys.argv[1] == 'fit':
        a = sys.argv
        fit(a[2], a[3], int(a[4]) if len(a) > 4 else 500, a[5] if len(a) > 5 else 'dynamic_dynesty',
            a[6] if len(a) > 6 else '')
