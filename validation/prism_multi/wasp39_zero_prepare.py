"""What does the zero point do? Light curves for wasp39_juliet.py, same blocks, bins and lamp curve as
lc_prism.npz, with the ramp fit changed:
  slopes: column sums, free intercept (no zero point), everything else as now; slope factor kept per bin.
  stcal: the JWST pipeline ramp fit (stcal OLS_C, optimal weighting), per pixel, on linearised blocks; each
         pixel flagged at 53 kDN on its own in each block; rates summed over rows +-5. No slope factor, no
         zero drift.
  stcalfix: the same, with each pixel's usable groups fixed for the whole visit.
  stcalcol: the pipeline ramp fit with the groups of the column limit (as our estimator) for every pixel
         in the column, so only the ramp-fit algorithm differs; the factor per bin is kept from slopes.
Run from validation/. Output: runs/wasp39/juliet/lc_slopes.npz, lc_stcal.npz, lc_stcalfix.npz, lc_stcalcol.npz.
"""
import sys
from pathlib import Path

import numpy as np
from jwst.datamodels import dqflags
from stcal.ramp_fitting import ramp_fit
from stcal.ramp_fitting.ramp_fit_class import RampData

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_colsum_lc as C  # noqa: E402
import wasp39_juliet as W  # noqa: E402

OUT = Path('runs/wasp39/juliet')
ref = np.load(OUT/'lc_prism.npz')
GROUP_TIME = 0.22616
SIG = 3e3


def p2p(y):
    d = np.diff(y)
    return 1.4826*np.median(np.abs(d - np.median(d)))/np.sqrt(2)


def to_bins(t, flux, wl, good, var=None, kappa=None):
    F, E, cen, K = [], [], [], []
    for lo, hi in zip(ref['lo'], ref['hi']):
        m = good & (wl >= lo) & (wl < hi)
        if not m.any():
            continue
        f = flux[:, m].sum(1)
        y = W.normalise(t, f, W.T0S['prism'])
        F.append(y)
        E.append(p2p(y) if var is None else np.sqrt(var[m].sum())/(np.median(f)/np.median(y)))
        cen.append(0.5*(lo + hi))
        K.append(1. if kappa is None else kappa(m))
    m = good & (wl > 0.6) & (wl < 5.3)
    white = W.normalise(t, flux[:, m].sum(1), W.T0S['prism'])
    w_err = p2p(white) if var is None else np.sqrt(var[m].sum())/np.median(flux[:, m].sum(1))
    return dict(t=t, flux=np.array(F), err=np.array(E), centres=cen, kappa_fit=K, kappa=np.ones(len(cen)), white=white,
                white_err=w_err, lo=np.array(cen) - 0.02, hi=np.array(cen) + 0.02)


# 1. free intercept on column sums
r = C.run('wasp39', None, directory='runs/prism_multi/means', quiet=True, sigma_reset=SIG)
t = r['times'] + (2400000.5 if r['times'][0] < 2.4e6 else 0.)
wl, flux, w, ms = r['wl'], r['flux'].astype(float), r['w'], r['mean_sum']
var = np.full(flux.shape[1], np.nan)
for j in range(flux.shape[1]):
    u = np.nonzero(w[:, j])[0]
    if not len(u):
        continue
    c = np.maximum(ms[u, j], 1.)
    cov = np.minimum.outer(c, c)/C.GAIN + 11*SIG**2
    cov[np.diag_indices(len(u))] += 11*C.READ_NOISE**2
    var[j] = w[u, j] @ cov @ w[u, j]/int(r['block'])
good = np.isfinite(wl) & np.isfinite(var) & np.all(np.isfinite(flux), axis=0)
kap = lambda m: r['resp_a'][m].sum()/r['resp_b'][m].sum()
out = to_bins(t, flux, wl, good, var, kap)
np.savez(OUT/'lc_slopes.npz', **out)
print(f'slopes: {len(t)} blocks, {len(out["centres"])} bins, median formal error {1e6*np.median(out["err"]):.0f} ppm; '
      f'weights sum at col 110 {w[:, np.searchsorted(r["cols"], 110)].sum():.2e}')

# 2. the pipeline's ramp fit
ramps, times, first, rows, cols, block = C.load_blocks(C.VISITS['wasp39'], 'runs/prism_multi/means')
keep = first >= 1000
ramps = ramps[keep].astype(np.float32)
for rr, cc in C.HOT:
    if rr in rows and cc in cols:
        i, j = list(rows).index(rr), list(cols).index(cc)
        ramps[:, :, i, j] = 0.5*(ramps[:, :, i, j - 1] + ramps[:, :, i, j + 1])
L = C.own_curve('lamp')
lin = np.stack([L(ramps[k]) for k in range(len(ramps))]).astype(np.float32)
flags = dqflags.pixel
med = np.median(ramps, axis=0)
rs = np.abs(rows - 15) <= 5
pk = med[:, rs].max(1)
pk = np.maximum(np.maximum(pk, np.roll(pk, 1, 1)), np.roll(pk, -1, 1))
col_sat = np.broadcast_to((pk >= 53e3)[:, None, :], med.shape)
masks = {'stcal': np.maximum.accumulate(ramps >= 53e3, axis=1),
         'stcalfix': np.broadcast_to(np.maximum.accumulate(med >= 53e3, axis=0), ramps.shape),
         'stcalcol': np.broadcast_to(col_sat, ramps.shape)}
wl2 = C.wavelengths(cols)
for name, sat in masks.items():
    gdq = np.where(sat, flags['SATURATED'], 0).astype(np.uint8)
    n_ = (~sat).sum(1)
    print(f'{name}: pixels in rows +-5 whose usable groups change through the visit: {np.mean(n_[:, rs].min(0) != n_[:, rs].max(0)):.4f} of all, '
          f'{(n_[:, rs].min(0) != n_[:, rs].max(0)).sum()} pixels')
    nb, ng, nr, nc = lin.shape
    d = RampData()
    d.set_arrays(lin.copy(), gdq, np.zeros((nr, nc), np.uint32), np.zeros((nr, nc), np.float32))
    d.set_meta(name='NIRSPEC', frame_time=GROUP_TIME, group_time=GROUP_TIME, groupgap=0, nframes=1, drop_frames1=None)
    d.set_dqflags(dict(flags))
    d.suppress_one_group_ramps = True
    rn = np.full((nr, nc), C.READ_NOISE*np.sqrt(2), np.float32)
    gain = np.full((nr, nc), C.GAIN, np.float32)
    integ = ramp_fit.ramp_fit_data(d, False, rn, gain, 'OLS_C', 'optimal', 'none')[1]
    rate = np.asarray(integ['slope'], dtype=float)*GROUP_TIME   # DN per group, (blocks, rows, cols)
    fx = np.nansum(rate[:, rs], axis=1)
    good = np.isfinite(wl2) & np.all(np.isfinite(fx), axis=0) & (np.median(fx, axis=0) > 0)
    out = to_bins(t, fx, wl2, good, None, kap if name == 'stcalcol' else None)
    np.savez(OUT/f'lc_{name}.npz', **out)
    print(f'{name}: {len(out["centres"])} bins, median error {1e6*np.median(out["err"]):.0f} ppm, white p2p {1e6*p2p(out["white"]):.0f} ppm', flush=True)
