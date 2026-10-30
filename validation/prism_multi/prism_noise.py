"""Empirical read noise, gain and inter-pixel correlation of PRISM ramps from the integrations
themselves (photon transfer), processed as in prism_reduce_ramps.py (raw minus the CRDS
superbias, minus the median of the background rows per integration, group and column).

Per pixel and increment k >= 1 (d_k = x_k - x_(k-1), the superbias and reset level cancel), the
variance over integrations is taken from differences of consecutive integrations (slow trends
cancel), var(d_i - d_(i+1))/2, robust (1.4826 MAD, then 5-sigma clipped standard deviation),
in chunks of CHUNK integrations, averaged over chunks. The first MODES principal components
of the differences over the pixels are removed first, per increment: pointing jitter across
the dispersion moves the steep trace profile and correlates bright pixels along a row
(r ~ +0.35) and across rows (r ~ -0.17); the variance is scaled by the degrees of freedom
removed:

  var(d_k) = 2 sigma_read^2 + m_k/g        (DN; m_k the mean increment, g in e-/DN)

fitted over pixels whose charge at the end of the increment is below Q_MAX (non-linearity and
the brighter-fatter effect lower the variance at high charge). The covariance of d_k with the
horizontal and vertical neighbours (same differencing and clipping) gives the inter-pixel
correlation r = cov/var; capacitive coupling alpha per neighbour makes r ~ 2 alpha and lowers
the variance by ~(1 - 8 alpha), so the photon-transfer gain is high by ~1/(1 - 8 alpha).
  python prism_noise.py <uncal.fits> <out.json> <out.png> [first int] [last int]
"""
import sys, os, json
from pathlib import Path
import numpy as np
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prism_reduce_ramps import ROWS, COLS, references, crop  # noqa: E402

CHUNK, Q_MAX, CLIP, MODES = 200, 2e4, 5., 3


def robust_var(a, axis=0):
    """Variance after clipping at CLIP x 1.4826 MAD about the median."""
    med = np.median(a, axis=axis, keepdims=True)
    mad = 1.4826*np.median(np.abs(a - med), axis=axis, keepdims=True)
    good = np.abs(a - med) < CLIP*np.maximum(mad, 1e-3)
    n = good.sum(axis)
    mean = np.where(good, a, 0).sum(axis)/n
    return np.where(good, (a - np.expand_dims(mean, axis))**2, 0).sum(axis)/(n - 1), good


def remove_modes(pair, good):
    """Pairs minus their first MODES principal components over the pixels, per increment
    (pointing jitter and flux changes common to many pixels; cosmic rays set to 0 first)."""
    out = np.empty_like(pair)
    n = pair.shape[0]
    for k in range(pair.shape[1]):
        a = np.where(good[:, k], pair[:, k], 0.).reshape(n, -1)
        u, s, vt = np.linalg.svd(a, full_matrices=False)
        common = (u[:, :MODES]*s[:MODES]) @ vt[:MODES]
        out[:, k] = (pair[:, k].reshape(n, -1) - common).reshape(pair[:, k].shape)
    return out


def main():
    path, out_json, out_png = sys.argv[1:4]
    i0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    i1 = int(sys.argv[5]) if len(sys.argv) > 5 else None
    header = fits.getheader(path)
    refs = references(header)
    bias_full = fits.getdata(refs['superbias'], 'SCI').astype(np.float32)
    if bias_full.shape != (header['SUBSIZE2'], header['SUBSIZE1']):
        r0, c0 = header['SUBSTRT2'] - 1, header['SUBSTRT1'] - 1
        bias_full = bias_full[r0:r0 + header['SUBSIZE2'], c0:c0 + header['SUBSIZE1']]
    mask = crop(refs['mask'], 'DQ', header) != 0
    background_rows = np.r_[0:5, 27:32]
    sums = dict(var=0., cov_h=0., cov_v=0., mean=0., charge=0.)
    n_chunks = 0
    with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdul:
        sci = hdul['SCI']
        bzero = sci.header.get('BZERO', 0)
        i1 = sci.shape[0] if i1 is None else i1
        for s in range(i0, i1 - CHUNK + 1, CHUNK):
            raw = np.asarray(sci.data[s:s + CHUNK], dtype=np.float32) + bzero
            raw -= bias_full
            raw -= np.median(raw[:, :, background_rows], axis=2, keepdims=True)
            x = raw[:, :, ROWS, COLS]
            d = np.diff(x, axis=1)                               # (ints, k = 1.., rows, cols)
            pair = (d[1::2] - d[0::2])/np.sqrt(2)                # trends cancel; var = var(d)
            _, good = robust_var(pair)
            pair = remove_modes(pair, good)
            var, good = robust_var(pair)
            var *= (pair.shape[0] - 1)/(pair.shape[0] - 1 - MODES)
            g_h = good[..., :-1] & good[..., 1:]
            g_v = good[..., :-1, :] & good[..., 1:, :]
            cov_h = (np.where(g_h, pair[..., :-1]*pair[..., 1:], 0).sum(0)/g_h.sum(0))
            cov_v = (np.where(g_v, pair[..., :-1, :]*pair[..., 1:, :], 0).sum(0)/g_v.sum(0))
            sums['var'] = sums['var'] + var
            sums['cov_h'] = sums['cov_h'] + cov_h
            sums['cov_v'] = sums['cov_v'] + cov_v
            sums['mean'] = sums['mean'] + d.mean(0)
            sums['charge'] = sums['charge'] + x[:, 1:].mean(0)
            n_chunks += 1
            print(f'integrations {s}-{s + CHUNK - 1}', flush=True)
            del raw, x, d, pair
    v = {k: s/n_chunks for k, s in sums.items()}
    near = mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            near |= np.roll(np.roll(mask, dy, 0), dx, 1)
    sel = ~near[None] & (v['charge'] < Q_MAX) & (v['mean'] > -50)
    sel &= np.arange(v['mean'].shape[0])[:, None, None] >= 0
    m, var = v['mean'][sel], v['var'][sel]
    # straight line var = a + b m, weighted by 1/var (the error of a variance is ~ var
    # sqrt(2/N)), clipping relative residuals iteratively
    keep = np.ones(m.size, bool)
    a, b = 100., 0.7
    for _ in range(8):
        w = 1/np.maximum(a + b*m[keep], 1.)
        A = np.vstack([w, m[keep]*w]).T
        (a, b), *_ = np.linalg.lstsq(A, var[keep]*w, rcond=None)
        res = var/(a + b*m) - 1
        s = 1.4826*np.median(np.abs(res[keep]))
        keep = np.abs(res) < 5*s
    read = float(np.sqrt(max(a, 0)/2))
    gain = float(1/b)
    dark = sel & (v['mean'] < 20)
    read_dark = float(np.sqrt(np.median(v['var'][dark])/2))
    bright = sel & (v['mean'] > 2e3)
    r_h = float(np.median((v['cov_h'] / np.sqrt(v['var'][..., :-1]*v['var'][..., 1:]))
                          [bright[..., :-1] & bright[..., 1:]]))
    r_v = float(np.median((v['cov_v'] / np.sqrt(v['var'][..., :-1, :]*v['var'][..., 1:, :]))
                          [bright[..., :-1, :] & bright[..., 1:, :]]))
    r_dark = float(np.median((v['cov_h'] / np.sqrt(v['var'][..., :-1]*v['var'][..., 1:]))
                             [dark[..., :-1] & dark[..., 1:]]))
    alpha = (r_h + r_v)/4                                  # r ~ 2 alpha per orientation
    result = dict(file=Path(path).name, integrations=[i0, i1], chunks=n_chunks, Q_MAX=Q_MAX,
                  read_noise_dn=read, read_noise_dark_pixels_dn=read_dark, gain_e_per_dn=gain,
                  gain_ipc_corrected=gain*(1 - 8*alpha), corr_horizontal=r_h,
                  corr_vertical=r_v, corr_dark_pixels=r_dark, alpha_estimate=alpha,
                  n_pixels_fit=int(keep.sum()), residual_rms=float(s))
    json.dump(result, open(out_json, 'w'), indent=1)
    np.savez_compressed(out_json.removesuffix('.json') + '.npz', near_bad=near,
                        **{k: np.asarray(a, np.float32) for k, a in v.items()})
    print(json.dumps(result, indent=1), flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(m[keep], var[keep], ',', color='C0', alpha=0.5)
    axes[0].plot(m[~keep], var[~keep], ',', color='C3')
    grid = np.linspace(0, m.max(), 50)
    axes[0].plot(grid, a + b*grid, 'k-', label=f'2 sigma^2 + m/g: sigma {read:.2f} DN, '
                 f'g {gain:.3f} e-/DN')
    axes[0].set_xlabel('mean increment m (DN)')
    axes[0].set_ylabel('variance of the increment (DN^2)')
    axes[0].legend(fontsize=8)
    lo = m < 200
    axes[1].plot(m[lo], var[lo], '.', ms=2)
    axes[1].plot(grid[grid < 200], a + b*grid[grid < 200], 'k-')
    axes[1].set_xlabel('mean increment m (DN)')
    axes[1].set_title(f'faint pixels: read noise {read:.2f} DN (fit), {read_dark:.2f} DN '
                      '(median of m < 20)', fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(f"{Path(path).name}, integrations {i0}-{i1}: photon transfer (charge at the "
                 f"end of the increment < {Q_MAX:.0f} DN)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)


if __name__ == '__main__':
    main()
