"""Light curves from linearised column sums, with the reset as a zero point (Model A of
cloude_brainstorming.md).

Picture: charge moves between rows but is not lost until a pixel fills, so every pixel is passed
through one own curve (lamp ramps) and the rows of a column are added. Before the first fill the sum
grows as light x time from the reset. Per column, the light of each block of integrations is a
generalised least-squares line through the reset, using the reads before any pixel of the column or
its neighbours passes XMAX; the covariance of the reads is photon (cumulative), read and reset noise.
SIGMA_RESET large is the usual ramp fit (slopes only).

  python prism_colsum_lc.py <target> <out prefix> [--xmax 53000] [--reset 27.9] [--curve lamp|0024]
      [--curve-file npy] [--half-rows 5] [--orbit free|wasp39]
Run from validation/. target: a key of VISITS. Saves <prefix>.npz: times, column fluxes, bin depths.
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import batman
from astropy.io import fits
from scipy.optimize import least_squares, minimize_scalar

CRDS = Path.home() / 'crds_cache/references/jwst/nirspec'
LAMP_CURVE = 'runs/prism_multi/brainstorm/lamp_own_curve.npy'
SPEC = 'runs/wasp39/prism/spec_trunccrds_seg001.npz'
WIDE_LD = 'wasp39/results/prism_spectrum_best_wide.npz'
SC, GAIN, READ_NOISE = 6e4, 1.4, 7.1
HOT = ((14, 125), (21, 130), (9, 257))
EDGES = np.round(np.arange(0.60, 5.3201, 0.04), 2)
# orbit fixed for WASP-39 b (Carter, May et al. 2024), free otherwise (from the white light)
ORBITS = {'wasp39': dict(per=4.0552842, a=11.390, inc=87.7369)}
VISITS = {
    'wasp39': 'wasp39_04101',
    'trappist1a': 'trappist1_1331o001_04101',
    'trappist1b': 'trappist1_1331o002_04101',
    'trappist1c': 'trappist1_1331o003_04101',
    'trappist1d': 'trappist1_1331o104_04101',
    'wasp103': 'wasp103_04102',
    'hats72': 'hats72_04101',
    'toi3714': 'toi3714_04101',
    'toi3984': 'toi3984_04101',
    'kepler51': 'kepler51_04101',
    'lp791': 'lp791_04101',
    'ph2a': 'ph2_04101',
    'wasp6': 'wasp6_04101',
    'wasp19a': 'wasp19a_04101',
    'wasp19b': 'wasp19b_04102',
    'toi4010': 'toi4010_04102',
    'toi4010b': 'toi4010b_04102',
    'toi4010c': 'toi4010c_04102',
}
PERIODS = {
    'trappist1a': 10.0,
    'trappist1b': 10.0,
    'trappist1c': 10.0,
    'trappist1d': 10.0,
    'wasp103': 0.92554,
    'hats72': 7.3279,
    'toi3714': 2.1548,
    'toi3984': 4.3533,
    'kepler51': 45.155,
    'lp791': 4.9899,
    'ph2a': 282.5,
    'wasp6': 3.36101,
    'wasp19a': 0.78884,
    'wasp19b': 0.78884,
    'toi4010': 1.3483,
    'toi4010b': 1.3483,
    'toi4010c': 1.3483,
}


def load_blocks(pattern, directory='runs/prism_multi'):
    """Block medians of a visit: ramps (blocks, reads, rows, cols), times (MJD), first integrations,
    rows and columns."""
    files = sorted(f for f in glob.glob(f'{directory}/ramps_{pattern}_*.npz') if '.part' not in f)
    ramps, times, first = [], [], []
    for f in files:
        a = np.load(f)
        ramps.append(a['ramps'].astype(np.float32))
        times.append(a['mid_time'])
        first.append(a['first_int'])
        rows, cols, block = a['rows'], a['cols'], int(a['block'])
    return (np.concatenate(ramps), np.concatenate(times), np.concatenate(first), rows, cols, block)


def own_curve(kind='lamp', path=LAMP_CURVE, rows=(10, 21), cols=(100, 190)):
    """Linearising function L(x) (DN to DN, slope 1 at zero)."""
    if kind == 'lamp':
        e = np.load(path)
    else:
        lin = fits.getdata(CRDS / 'jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)
        xs = np.linspace(500, 5.3e4, 120)
        idx = [
            (i, j)
            for i in range(64 + rows[0], 64 + rows[1])
            for j in range(1024 + cols[0], 1024 + cols[1], 3)
        ]
        c = [
            sum(lin[k, i, j] * xs**k for k in range(1, lin.shape[0])) / lin[1, i, j] for i, j in idx
        ]
        z = np.stack([(xs / SC) ** n for n in range(2, 7)], 1)
        e = np.linalg.lstsq(z, np.mean(c, axis=0) / SC - xs / SC, rcond=None)[0]

    def linearise(x):
        u = np.asarray(x, float) / SC
        return (u + sum(c_ * u ** (n + 2) for n, c_ in enumerate(e))) * SC

    return linearise


def wavelengths(cols):
    """Wavelength of each subarray column (the slit fixes it; from the WASP-39 b extraction)."""
    spec = np.load(SPEC)
    out = np.full(len(cols), np.nan)
    for j, c in enumerate(cols):
        i = np.nonzero(spec['x'] == c)[0]
        if len(i):
            out[j] = spec['wavelengths'][i[0]]
    return out


def read_weights(mean_sum, allowed, n_rows, sigma_reset):
    """GLS weights w (reads, cols) so that sum_k w_k C_k is the light per group, and the variance of
    that light, given the mean column sum per read. mean_sum: (reads, cols)."""
    k_reads, nc = mean_sum.shape
    t = np.arange(1, k_reads + 1.0)
    w = np.zeros((k_reads, nc))
    var = np.full(nc, np.nan)
    for j in range(nc):
        use = np.nonzero(allowed[:, j])[0]
        if not len(use):
            use = np.array([0])
        c = np.maximum(mean_sum[use, j], 1.0)
        cov = np.minimum.outer(c, c) / GAIN + n_rows * sigma_reset**2
        cov[np.diag_indices(len(use))] += n_rows * READ_NOISE**2
        tt = t[use]
        if sigma_reset > 1e3 and len(use) == 1:  # slopes only with one read: no slope
            continue
        icov = np.linalg.inv(cov)
        den = tt @ icov @ tt
        w[use, j] = icov @ tt / den
        var[j] = 1 / den
    return w, var


def remove_zero_drift(sums, peak, cols, smooth=41):
    """Remove the slow drift of the zero level through a visit from all reads. In columns that never
    approach full, a line through reads 1+ extrapolated to the reset moves with an additive offset but
    not with the light. sums: (blocks, reads, cols); peak: top counts per column at the last read."""
    from scipy.ndimage import median_filter

    k_reads = sums.shape[1]
    tt = np.arange(2, k_reads + 1.0)
    design = np.stack([tt, np.ones(k_reads - 1)], 1)
    sel = (peak < 35e3) & (peak > 3e3) & (cols > 30)
    icpt = np.einsum('rk,bkc->brc', np.linalg.pinv(design), sums[:, 1:][:, :, sel])[:, 1]
    z = np.median(icpt - np.median(icpt, axis=0), axis=1)
    z = median_filter(z, smooth, mode='nearest')
    return sums - z[:, None, None]


def column_fluxes(
    ramps, rows, cols, center, half_rows, xmax, sigma_reset, linearise, zero_correct=True
):
    """Light per block and column from the linearised sums: (blocks, cols), weights, reads used."""
    rsel = np.abs(rows - center) <= half_rows
    keep = np.ones(ramps.shape[2:], bool)
    ramps = ramps.copy()
    for r, c in HOT:  # hot pixel: dropping it breaks conservation; use its row neighbours
        if r in rows and c in cols:
            i, j = list(rows).index(r), list(cols).index(c)
            ramps[:, :, i, j] = 0.5 * (ramps[:, :, i, j - 1] + ramps[:, :, i, j + 1])
    med = np.median(ramps, axis=0)
    peak = np.where(keep, med, 0.0)[:, rsel].max(1)
    peak = np.maximum(np.maximum(peak, np.roll(peak, 1, 1)), np.roll(peak, -1, 1))
    allowed = peak < xmax
    chunks = np.array_split(np.arange(len(ramps)), max(1, len(ramps) // 100))
    sums = np.concatenate([(linearise(ramps[ch]) * keep)[:, :, rsel].sum(2) for ch in chunks])
    sums = remove_zero_drift(sums, med[-1, rsel].max(0), cols) if zero_correct else sums
    w, var = read_weights(np.median(sums, axis=0), allowed, int(rsel.sum()), sigma_reset)
    flux = (sums * w[None]).sum(1)
    return flux, w, allowed.sum(0), var, np.median(sums, axis=0)


def response_factor(mean_sum, w, reads):
    """Per column, A/B with B = sum w_k C_k and A = sum w_k t_k C'(t_k): what a fractional dimming does
    to the column's light estimate, for a ramp that isn't perfectly straight. C'(t_k) comes from the
    column's own increments. The first read's duration 1 + tau comes from columns with several reads
    well below the knee. Returns A, B and tau."""
    k_reads, nc = mean_sum.shape
    t = np.arange(1, k_reads + 1.0)
    inc = np.diff(np.r_[np.zeros((1, nc)), mean_sum], axis=0)
    with np.errstate(all='ignore'):
        ratio = inc[0] / inc[1]
    ok = (reads >= 4) & (mean_sum[1] > 2e4)
    tau = float(np.median(ratio[ok]) - 1) if ok.sum() > 3 else 0.0
    r = inc.copy()
    r[0] = inc[0] / (1 + tau)
    a, b = np.zeros(nc), (w * mean_sum).sum(0)
    for j in range(nc):
        n = max(int(reads[j]), 1)
        s = np.zeros(k_reads)
        if n == 1:
            s[0] = r[0, j]
        else:
            for k in range(n):
                if k == n - 1:  # the last read: one-sided
                    s[k] = r[k, j] + 0.5 * (r[k, j] - r[k - 1, j])
                else:
                    s[k] = 0.5 * (r[k, j] + r[k + 1, j])
        a[j] = (w[:, j] * t * s).sum()
    return a, b, tau


def transit_model(times, t0, rp, per, a, inc, q1, q2):
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w = t0, per, rp, a, inc, 0.0, 90.0
    p.limb_dark = 'quadratic'
    p.u = [2 * np.sqrt(q1) * q2, np.sqrt(q1) * (1 - 2 * q2)]
    return batman.TransitModel(p, times).light_curve(p)


def beta_factor(res, sizes=(5, 10, 30)):
    sigma, values = np.std(res), []
    for n in sizes:
        m = len(res) // n
        if m < 5:
            continue
        b = res[: m * n].reshape(m, n).mean(1)
        values.append(np.std(b) / (sigma / np.sqrt(n) * np.sqrt(m / (m - 1))))
    return max(1.0, float(np.mean(values))) if values else 1.0


def linear_fit(flux, times, shape, x, order):
    design = np.stack([x**k for k in range(order + 1)], 1) * shape[:, None]
    return flux - design @ np.linalg.lstsq(design, flux, rcond=None)[0]


def fit_white(flux, times, orbit, q1, q2, order):
    """Transit time, Rp/R* and, if the orbit is free, a/R* and impact parameter."""
    x = (times - times.mean()) / (times.max() - times.min())
    keep = np.ones_like(times, bool)
    t_guess = times[
        np.argmin(np.convolve(flux / np.median(flux), np.ones(21) / 21, 'same')[15:-15]) + 15
    ]

    def resid(p):
        if orbit.get('a'):
            t0, rp = p
            a, inc = orbit['a'], orbit['inc']
        else:
            t0, rp, a, b = p
            a = abs(a) + 1.01
            inc = np.degrees(np.arccos(min(abs(b), a) / a))
        s = transit_model(times, t0, abs(rp), orbit['per'], a, inc, q1, q2)
        return linear_fit(flux, times, s, x, order)[keep] / np.median(flux)

    p0 = [t_guess, np.sqrt(max(1 - np.percentile(flux, 2) / np.median(flux), 1e-3))]
    if not orbit.get('a'):
        # a/R* from a grid, to avoid local minima in the duration
        best = None
        for a0 in np.geomspace(4, 120, 12):
            for b0 in (0.2, 0.6):
                r = least_squares(resid, p0 + [a0, b0], x_scale=[1e-3, 1e-2, 1.0, 0.1], max_nfev=60)
                if best is None or r.cost < best.cost:
                    best = r
        fit = best
    else:
        fit = least_squares(resid, p0, x_scale=[1e-3, 1e-2], max_nfev=200)
    if orbit.get('a'):
        return dict(t0=fit.x[0], rp=abs(fit.x[1]), a=orbit['a'], inc=orbit['inc'])
    a = abs(fit.x[2]) + 1.01
    return dict(
        t0=fit.x[0],
        rp=abs(fit.x[1]),
        a=a,
        inc=float(np.degrees(np.arccos(min(abs(fit.x[3]), a) / a))),
    )


def fit_bin(flux, times, orb, per, q1, q2, order):
    """Depth (Rp/R*)^2, its error (residual scatter x beta) and the rms."""
    f = flux / np.median(flux)
    x = (times - times.mean()) / (times.max() - times.min())

    def res(rp):
        s = transit_model(times, orb['t0'], rp, per, orb['a'], orb['inc'], q1, q2)
        return linear_fit(f, times, s, x, order)

    rp0 = orb['rp']
    r = minimize_scalar(
        lambda v: np.sum(res(v) ** 2),
        bounds=(0.3 * rp0, 1.8 * rp0),
        method='bounded',
        options=dict(xatol=1e-7),
    )
    rp = r.x
    e = res(rp)
    s = transit_model(times, orb['t0'], rp, per, orb['a'], orb['inc'], q1, q2)
    ds = (transit_model(times, orb['t0'], rp + 1e-4, per, orb['a'], orb['inc'], q1, q2) - s) / 1e-4
    design = np.column_stack([ds] + [x**k * s for k in range(order + 1)])
    cov = np.linalg.pinv(design.T @ design) * np.var(e)
    err_rp = np.sqrt(cov[0, 0]) * beta_factor(e)
    return rp**2, 2 * rp * err_rp, np.std(e)


def run(
    target,
    prefix,
    xmax=53e3,
    sigma_reset=27.9,
    curve='lamp',
    curve_file=LAMP_CURVE,
    half_rows=5,
    skip=1000,
    order=1,
    edges=EDGES,
    center=None,
    quiet=False,
    directory='runs/prism_multi',
    free_ld=False,
    zero_correct=True,
):
    ramps, times, first, rows, cols, block = load_blocks(VISITS[target], directory)
    use = first >= skip
    ramps, times, first = ramps[use], times[use], first[use]
    med = np.median(ramps[:, 0], axis=0)
    prof = np.median(med[:, (cols > 80) & (cols < 200)], axis=1)
    center = int(rows[np.argmax(prof)]) if center is None else center
    linearise = own_curve(curve, curve_file)
    flux, w, reads, var, mean_sum = column_fluxes(
        ramps, rows, cols, center, half_rows, xmax, sigma_reset, linearise, zero_correct
    )
    resp_a, resp_b, tau = response_factor(mean_sum, w, reads)
    wl = wavelengths(cols)
    good = np.isfinite(wl) & np.isfinite(var) & np.all(np.isfinite(flux), axis=0)
    wide = np.load(WIDE_LD)
    ok = np.isfinite(wide['centres']) & np.isfinite(wide['q1'])
    q1i = lambda c: np.interp(c, wide['centres'][ok], wide['q1'][ok])
    q2i = lambda c: np.interp(c, wide['centres'][ok], wide['q2'][ok])
    wband = good & (wl >= 0.6) & (wl < 5.3)
    white = flux[:, wband].sum(1)
    orbit = dict(ORBITS.get(target, {}))
    orbit.setdefault('per', PERIODS.get(target, 10.0))
    # the white light fixes the orbit; a robust clip of block outliers (bad blocks, flares)
    q1w, q2w = q1i(1.5), q2i(1.5)
    if free_ld:  # another star: one limb darkening for all bins, from the white light
        best = None
        for q1w_ in (0.05, 0.2, 0.5):
            for q2w_ in (0.1, 0.3, 0.5):
                o = fit_white(white, times, orbit, q1w_, q2w_, order)
                x_ = (times - times.mean()) / (times.max() - times.min())
                s_ = transit_model(
                    times, o['t0'], o['rp'], orbit['per'], o['a'], o['inc'], q1w_, q2w_
                )
                c_ = np.sum(linear_fit(white / np.median(white), times, s_, x_, order) ** 2)
                if best is None or c_ < best[0]:
                    best = (c_, o, q1w_, q2w_)
        _, orb, q1w, q2w = best
        q1i, q2i = (lambda c: q1w), (lambda c: q2w)
    else:
        orb = fit_white(white, times, orbit, q1w, q2w, order)
    per = orbit['per']
    depth, error, rms, nc, mean_reads, kappa = [], [], [], [], [], []
    centres = 0.5 * (edges[:-1] + edges[1:])
    for lo, hi, c in zip(edges[:-1], edges[1:], centres):
        m = good & (wl >= lo) & (wl < hi)
        if not m.any():
            depth.append(np.nan), error.append(np.nan), rms.append(np.nan), nc.append(0)
            mean_reads.append(np.nan), kappa.append(np.nan)
            continue
        d, e, s = fit_bin(flux[:, m].sum(1), times, orb, per, q1i(c), q2i(c), order)
        depth.append(d), error.append(e), rms.append(s), nc.append(int(m.sum()))
        mean_reads.append(float(np.median(reads[m])))
        kappa.append(resp_a[m].sum() / resp_b[m].sum())
    results = dict(
        times=times,
        flux=flux.astype(np.float32),
        wl=wl,
        cols=cols,
        reads=reads,
        edges=edges,
        centres=centres,
        depth=np.array(depth),
        error=np.array(error),
        rms=np.array(rms),
        ncolumns=np.array(nc),
        mean_reads=np.array(mean_reads),
        kappa=np.array(kappa),
        resp_a=resp_a,
        resp_b=resp_b,
        tau=tau,
        w=w,
        mean_sum=mean_sum,
        orbit=json.dumps({k: float(v) for k, v in orb.items()}),
        center=center,
        block=block,
        settings=json.dumps(
            dict(
                target=target,
                xmax=xmax,
                sigma_reset=sigma_reset,
                curve=curve,
                half_rows=half_rows,
                skip=skip,
                order=order,
            )
        ),
    )
    if prefix:
        np.savez(f'{prefix}.npz', **results)
    if not quiet:
        print(
            f'{target}: center row {center}, {len(times)} blocks, orbit {orb}, median error '
            f'{1e6 * np.nanmedian(results["error"]):.0f} ppm, tau {tau:.4f}',
            flush=True,
        )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('target')
    ap.add_argument('prefix')
    ap.add_argument('--xmax', type=float, default=53e3)
    ap.add_argument('--reset', type=float, default=27.9)
    ap.add_argument('--curve', default='lamp')
    ap.add_argument('--curve-file', default=LAMP_CURVE)
    ap.add_argument('--half-rows', type=int, default=5)
    ap.add_argument('--order', type=int, default=1)
    a = ap.parse_args()
    run(a.target, a.prefix, a.xmax, a.reset, a.curve, a.curve_file, a.half_rows, order=a.order)


if __name__ == '__main__':
    main()
