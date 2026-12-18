"""Is the plain sum diluted at the red end? Optimal (row-covariance) weights are negative on unlit rows, so they also
subtract any level that the unlit rows share. If that level does not transit (background, dark, residual bias), the plain
sum's depth is shallow by B*24/F and the optimal depth by B*sum(w)/F.
Test per bin: (1) the transit depth of the unlit rows alone (regression of their summed rate on the transit shape from the
zopt fit, with a linear trend): ~0 => the level does not transit; (2) the dilution predicted from the unlit level B
against the measured opt - sum depth difference.
  python prism_multi/opt_dilution_test.py <visit> ...     (from validation/, PYTHONPATH=prism_multi)"""
import sys
import numpy as np
import flag_pipeline_fit as P
import flag_pipeline_plots as FP


def main(v):
    D = P.load(v); fits = FP.fits_table(v); sel = np.load(P.OUT/v/'white_mcmc.npz')['sel']; th = D['th'][sel]
    R = np.load(P.OUT/v/'zcalr_rates.npy', mmap_mode='r')
    z = np.load(P.OUT/v/'zopt_scheme.npz'); W, prof = z['w_cov'].astype(float), z['prof'].astype(float)
    full = np.load(P.OUT/'calib'/f'full_{v}.npz')
    pn = prof/np.maximum(prof.sum(0), 1e-30)
    unlit = pn < 2e-3                                                 # rows with < 0.2 % of the column's light
    X = np.c_[np.ones_like(th), th]
    shapes = []
    for k, f in fits.items():                                         # common transit shape: fits that kept every point
        m = np.asarray(f.get('model', []), float)
        if not k.startswith('zopt|') or len(m) != len(th) or not np.isfinite(m).all(): continue
        hi = m > np.percentile(m, 60)
        base = X @ np.linalg.lstsq(X[hi], m[hi], rcond=None)[0]
        shapes.append((1 - m/base)/(1 - m/base).max())
    s = np.median(shapes, 0)
    rows = []
    for j in np.where(D['good'] & ~D['aff'])[0]:
        k = f'zopt|{j}'
        if k not in fits or f'zcal|{j}' not in fits: continue
        f = fits[k]
        A = np.c_[np.ones_like(th), th - th.mean(), s]
        cols = D['bc'][j]
        x = np.asarray(R[:, :, cols], float)[sel]                          # (nb, rows, 3)
        ul = unlit[:, cols]
        fsum = x.sum((1, 2)); fun = (x*ul[None]).sum((1, 2)); flit = fsum - fun
        def dep(y):
            c, *_ = np.linalg.lstsq(A, y, rcond=None); r = y - A @ c
            cov = np.linalg.inv(A.T @ A)*np.var(r)*len(y)/(len(y) - 3)
            return c[2], np.sqrt(cov[2, 2]), c[0]
        cs, es_, as_ = dep(fsum); cu, eu, au = dep(fun); cl, el, al = dep(flit)
        nun = ul.sum(0)                                               # unlit rows per column
        B = au/nun.sum()                                              # mean unlit level per row (rate units, per block)
        wsum_unlit = (W[:, cols]*ul).sum()                            # weight the optimal sum gives the unlit rows
        F = al                                                        # lit light
        pred = (nun.sum() - wsum_unlit)*B/F                           # fractional dilution of the sum relative to opt
        dz, do = fits[f'zcal|{j}']['depth'], f['depth']
        rows.append((D['wlb'][j], F, B, au/as_, cu/cs/(au/as_), eu/abs(cs)/(au/as_), pred*dz[0],
                     do[0] - dz[0], np.hypot(0.5*(do[1] + do[2]), 0.5*(dz[1] + dz[2]))*0 + 0.5*(dz[1] + dz[2])))
    a = np.array(rows)
    out = [f'{v}: unlit rows (< 0.2 % of the light); per bin: lit light F, unlit level per row B, unlit share of the sum, '
           'unlit rows fractional transit relative to the sum (1 = transits like the star, 0 = does not), dilution predicted if it did not transit (ppm) vs opt - sum measured (ppm)']
    for lo, hi in [(0.6, 1), (1, 2), (2, 3), (3, 4), (4, 4.5), (4.5, 5), (5, 5.5)]:
        q = (a[:, 0] >= lo) & (a[:, 0] < hi)
        if q.sum() < 2: continue
        n = q.sum()
        wt = 1/a[q, 5]**2; tr = (a[q, 4]*wt).sum()/wt.sum(); etr = 1/np.sqrt(wt.sum())
        out.append(f'  {lo:.1f}-{hi:.1f} um n={n:3d}  F {np.median(a[q,1]):9.0f}  B {np.median(a[q,2]):7.2f}  '
                   f'unlit share {100*np.median(a[q,3]):6.2f} %  unlit/sum transit {tr:+.4f} +- {etr:.4f}  '
                   f'pred {np.mean(a[q,6]):+6.0f}  meas {np.mean(a[q,7]):+6.0f} +- {np.std(a[q,7])/np.sqrt(n):4.0f}')
    txt = '\n'.join(out); print(txt, f'  ({len(shapes)} fits give the shape)'); (P.OUT/v/'opt_dilution.txt').write_text(txt + '\n')
    np.save(P.OUT/v/'opt_dilution.npy', a)


if __name__ == '__main__':
    for v_ in sys.argv[1:]: main(v_)
