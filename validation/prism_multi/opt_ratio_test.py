"""Is the optimal - sum depth difference real? Ratio light curve per bin: F_opt/F_sum = c (1 - (d_opt - d_sum) s(t)) with
a linear trend; the slope on the transit shape s gives d_opt - d_sum with errors from the ratio's own scatter (noise the
two share cancels). Also pooled over all unflagged columns of a range (one ratio light curve per range).
  python prism_multi/opt_ratio_test.py <visit> ..."""
import sys
import numpy as np
import flag_pipeline_fit as P
import flag_pipeline_plots as FP


def shape(v, fits, th):
    X = np.c_[np.ones_like(th), th]; sh = []
    for k, f in fits.items():
        m = np.asarray(f.get('model', []), float)
        if k.startswith('zopt|') and len(m) == len(th) and np.isfinite(m).all():
            hi = m > np.percentile(m, 60); base = X @ np.linalg.lstsq(X[hi], m[hi], rcond=None)[0]
            sh.append((1 - m/base)/(1 - m/base).max())
    return np.median(sh, 0)


def reg(y, A):
    c, *_ = np.linalg.lstsq(A, y, rcond=None); r = y - A @ c
    r0 = r - np.median(r); sd = 1.4826*np.median(np.abs(r0)); ok = np.abs(r0) < 5*sd
    c, *_ = np.linalg.lstsq(A[ok], y[ok], rcond=None); r = y[ok] - A[ok] @ c
    cov = np.linalg.inv(A[ok].T @ A[ok])*np.var(r)*ok.sum()/(ok.sum() - A.shape[1])
    # red-noise inflation: rms of residuals binned by 10 vs white expectation
    nb = len(r)//10; rb = r[:nb*10].reshape(nb, 10).mean(1); beta = max(1.0, np.std(rb)/(np.std(r)/np.sqrt(10)))
    return c, np.sqrt(np.diag(cov))*beta, beta


def main(v):
    D = P.load(v); fits = FP.fits_table(v); sel = np.load(P.OUT/v/'white_mcmc.npz')['sel']; th = D['th'][sel]
    s = shape(v, fits, th)
    A = np.c_[np.ones_like(th), th - th.mean(), s]
    Fo, Fs = D['F']['zopt'][sel], D['F']['zcal'][sel]
    wl, un = D['wlb'], D['good'] & ~D['aff']
    dep = {}
    for j in np.where(un)[0]:
        if f'zopt|{j}' in fits:
            dep[j] = fits[f'zopt|{j}']['depth'][0] - fits[f'zcal|{j}']['depth'][0]
    out = [f'{v}: ratio light curves F_opt/F_sum; d_opt - d_sum (ppm) per range: inverse-variance mean of the bins '
           '[chi2/n of bins about it] | pooled ratio of summed fluxes | emcee mean difference']
    rows = []
    for j in dep:
        c, e, beta = reg(Fo[:, j]/Fs[:, j], A)
        rows.append((wl[j], -c[2]/c[0]*1e6, e[2]/c[0]*1e6, dep[j], beta))
    a = np.array(rows)
    for lo, hi in [(0.6, 1), (1, 2), (2, 3), (3, 4), (4, 4.5), (4.5, 5), (5, 5.5)]:
        q = (a[:, 0] >= lo) & (a[:, 0] < hi); js = [j for j in dep if lo <= wl[j] < hi]
        if q.sum() < 2: continue
        w = 1/a[q, 2]**2; mu = (a[q, 1]*w).sum()/w.sum(); emu = 1/np.sqrt(w.sum()); chi = np.mean(((a[q, 1] - mu)/a[q, 2])**2)
        cp, ep, _ = reg(Fo[:, js].sum(1)/Fs[:, js].sum(1), A)
        out.append(f'  {lo:.1f}-{hi:.1f} um n={q.sum():3d}  bins {mu:+6.0f} +- {emu:4.0f} [chi2/n {chi:4.2f}]  '
                   f'pooled {-cp[2]/cp[0]*1e6:+6.0f} +- {ep[2]/cp[0]*1e6:4.0f}   emcee {a[q,3].mean():+6.0f}   '
                   f'red-noise beta {np.median(a[q,4]):.2f}')
    txt = '\n'.join(out); print(txt); (P.OUT/v/'opt_ratio.txt').write_text(txt + '\n')
    np.save(P.OUT/v/'opt_ratio.npy', a)


if __name__ == '__main__':
    for v_ in sys.argv[1:]: main(v_)
