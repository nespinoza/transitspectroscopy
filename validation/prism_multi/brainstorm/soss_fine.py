"""SOSS truth at the PRISM resolution, per PRISM bin. PRISM resolves about 0.04 um near 1.2 um and
its 0.04 um bins hold whole columns, so sharp 0.04 um SOSS bins are not what PRISM measures:
spectral features smear and each bin's mean wavelength differs from its centre. Here SOSS is
fitted in 0.01 um bins (orbit and limb darkening as in the SOSS spectrum of the WASP-39 b
study), and for each PRISM column the flux-weighted depth through a Gaussian line profile is
computed.
  python prism_multi/brainstorm/soss_fine.py      (from validation/)
Output: runs/prism_multi/brainstorm/soss_fine.npz. truth_for_bins() is imported by other
scripts.
"""

import sys

import numpy as np

sys.path.insert(0, 'prism_multi')
import prism_colsum_lc as C

OUT = 'runs/prism_multi/brainstorm/soss_fine.npz'
R = 'runs/wasp39/soss/'
PER, A_RS, INC = 4.0552842, 11.390, 87.7369
T0 = 2459787.5567843


def fit_fine(step=0.01):
    rows = []
    for order, lo, hi in ((2, 0.60, 0.85), (1, 0.85, 2.84)):
        d = np.load(f'{R}spec_self_optimal_order{order}.npz')
        wide = np.load(f'{R}spectrum_self_wide_order{order}.npz')
        ok = np.isfinite(wide['centres']) & np.isfinite(wide['q1'])
        times, spectra, wl = d['times'], d['spectra'], d['wavelengths']
        good = np.isfinite(wl) & (np.mean(~np.isfinite(spectra), 0) < 0.01)
        orb = dict(t0=T0, rp=0.145, a=A_RS, inc=INC)
        edges = np.arange(lo, hi + step / 2, step)
        for a, b in zip(edges[:-1], edges[1:]):
            m = good & (wl >= a) & (wl < b)
            if not m.any():
                continue
            c = 0.5 * (a + b)
            f = np.nansum(spectra[:, m], 1)
            q1 = np.interp(c, wide['centres'][ok], wide['q1'][ok])
            q2 = np.interp(c, wide['centres'][ok], wide['q2'][ok])
            depth, err, _ = C.fit_bin(f, times, orb, PER, q1, q2, 1)
            rows.append((c, depth, err, np.median(f) / m.sum()))
    return np.array(rows)


def truth_for_bins(edges, wl_cols, weight_cols, fwhm_pixels, fine=None):
    """Expected PRISM bin depth and the error of it from SOSS; columns weighted by their flux."""
    if fine is None:
        fine = np.load(OUT)['fine']
    lam, dep, err, flux = fine.T
    good_cols = np.isfinite(wl_cols)
    order = np.argsort(wl_cols[good_cols])
    disp = np.gradient(wl_cols[good_cols][order])
    per_pixel = np.interp(wl_cols, wl_cols[good_cols][order], np.abs(disp))
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = np.nonzero(good_cols & (wl_cols >= lo) & (wl_cols < hi))[0]
        if not len(m) or lo < 0.6 or hi > 2.84:
            out.append((np.nan, np.nan))
            continue
        kernel = np.zeros_like(lam)
        for j in m:
            sigma = max(fwhm_pixels * per_pixel[j], 1e-3) / 2.355
            # a pixel integrates over its own width too
            sigma = np.hypot(sigma, per_pixel[j] / np.sqrt(12))
            kernel += weight_cols[j] * np.exp(-0.5 * ((lam - wl_cols[j]) / sigma) ** 2) / sigma
        w = kernel * flux
        w = w / w.sum()
        out.append((np.sum(w * dep), np.sqrt(np.sum((w * err) ** 2))))
    return np.array(out)


if __name__ == '__main__':
    fine = fit_fine()
    np.savez(OUT, fine=fine)
    print(
        'SOSS fine bins',
        len(fine),
        'median depth',
        np.median(fine[:, 1]),
        'median err',
        np.median(fine[:, 2]),
    )
