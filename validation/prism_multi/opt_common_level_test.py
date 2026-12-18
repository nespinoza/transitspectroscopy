"""A level shared by the empty rows that changes during the transit (bias drift, background) enters the plain sum 24 times
and the optimal sum ~sum(w) times. Average the emptiest rows (profile < 1e-4 of the column's light) over every column of a
wavelength range, regress b(t) on [1, t, transit shape], and convert: sum - opt depth bias = (24 - sum w) * c_b / F.
  python prism_multi/opt_common_level_test.py <visit> ..."""
import sys
import numpy as np
import flag_pipeline_fit as P
import flag_pipeline_plots as FP


def main(v):
    D = P.load(v); fits = FP.fits_table(v); sel = np.load(P.OUT/v/'white_mcmc.npz')['sel']; th = D['th'][sel]
    X = np.c_[np.ones_like(th), th]; shapes = []
    for k, f in fits.items():
        m = np.asarray(f.get('model', []), float)
        if k.startswith('zopt|') and len(m) == len(th) and np.isfinite(m).all():
            hi = m > np.percentile(m, 60); base = X @ np.linalg.lstsq(X[hi], m[hi], rcond=None)[0]
            shapes.append((1 - m/base)/(1 - m/base).max())
    s = np.median(shapes, 0); A = np.c_[np.ones_like(th), th - th.mean(), s]
    R = np.load(P.OUT/v/'zcalr_rates.npy', mmap_mode='r')
    z = np.load(P.OUT/v/'zopt_scheme.npz'); W, prof = z['w_cov'].astype(float), z['prof'].astype(float)
    pn = prof/np.maximum(prof.sum(0), 1e-30); empty = pn < 1e-4
    wl = np.load(P.OUT/v/'extract.npz')['wl']
    out = [f'{v}: emptiest rows (profile < 1e-4); b = mean rate per empty row; c_b its transit coefficient (rate units, '
           'negative = dims like a transit); implied sum - opt depth (ppm) = -(n_rows - sum w) c_b / F_lit; measured opt - sum']
    meas = {}
    full = np.load(P.OUT/'calib'/f'full_{v}.npz')
    for lo, hi in [(0.6, 1), (1, 2), (2, 3), (3, 4), (4, 4.5), (4.5, 5), (5, 5.5)]:
        cols = np.where((wl >= lo) & (wl < hi) & (prof.sum(0) > 50) & (empty.sum(0) >= 4))[0]
        if len(cols) < 3: continue
        x = np.asarray(R[:, :, cols], float)[sel]
        b = (x*empty[None, :, cols]).sum(1)/empty[:, cols].sum(0)     # (nb, cols): mean empty-row rate per column
        bm = b.mean(1)
        c, *_ = np.linalg.lstsq(A, bm, rcond=None); r = bm - A @ c
        e = np.sqrt(np.linalg.inv(A.T @ A)[2, 2]*np.var(r)*len(r)/(len(r) - 3))
        F = np.median(x.sum(1), 0)                                    # column light
        k = (W.shape[0] - W[:, cols].sum(0))                          # extra copies of a shared level in the sum
        imp = -np.median(k*c[2]/F)*1e6
        impe = np.median(k*e/F)*1e6
        # transit depth fraction: sum depth is depth*(F)/(F) -> a shared level dimming by c_b mimics extra depth k*c_b/F
        out.append(f'  {lo:.1f}-{hi:.1f} um  {len(cols):3d} cols  b {bm.mean():7.3f}  c_b {c[2]:+.4f} +- {e:.4f}  '
                   f'sum - sum w {np.median(k):5.1f}  implied sum - opt depth {imp:+6.0f} +- {impe:4.0f} ppm')
    txt = '\n'.join(out); print(txt); (P.OUT/v/'opt_common_level.txt').write_text(txt + '\n')


if __name__ == '__main__':
    for v_ in sys.argv[1:]: main(v_)
