"""Optimal (row-weighted) extraction of version 4's per-pixel rates.

Intuition. Version 4 adds all 24 rows of a column with equal weight. 90 % of the light falls in 4-6 rows, so at the red
end, where a column collects ~600 DN per group, the read noise of the unlit rows outweighs the photon noise. Weighting
each row by how much light it carries over how noisy it is (Horne 1986) keeps the signal and drops that noise.

Estimator, per column c, weights fixed once per visit (so they cannot follow the transit):
    P_r  = the column's fitted trace profile (trace_profile.profile_edges: two Gaussians with a common centre, the
           same fit that gives the model's edge light), integrated over each row and fitted to the median over blocks of
           the pixels' rates (version 4, zcalr_rates.npy); where the fit fails, that median itself (clipped at 0)
    V_r  = (1.4826 MAD of the block-to-block differences of its rate)^2 / 2   (white noise per block; the transit and
           slow trends cancel in the differences)
    w_r  = P_r / V_r
    F_c(t) = sum_r w_r rate_r(t) * sum_r P_r / sum_r w_r P_r     (on the scale of the plain sum)
Charge that the model leaves moving between rows no longer cancels exactly when the weights differ between rows; in the
bright core photon noise dominates, V_r ~ P_r and the weights are nearly flat, so it still cancels there (9 December
transit test: optimal weights pass, profile weights w = P fail).
Three weightings are compared: diagonal (w = P/V) with the fitted profile and with the median profile, and the row
covariance (w = C^-1 P, C from the block-to-block differences, shrunk 10 % to its diagonal), written as zopt: the plain
sum cancels noise that rows share with opposite signs (trace jitter, charge moving between rows), and only the
covariance keeps that. On WASP-39, with C from one half of the visit and scored on the other, the covariance weights cut
the block-to-block scatter to 0.95 (0.6-1 um), 0.77 (2-3 um), 0.60 (3-4 um) and 0.33-0.48 (above 4 um) of the sum's.
Noise check: each column's block-to-block scatter (1.4826 MAD of differences / sqrt 2) for the sum and the weighted sum.
  python prism_multi/opt_extract.py <visit>          (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/pipeline/<visit>/zopt_scheme.npz (read by flag_pipeline_fit.py as scheme 'zopt'), opt_extract.txt
"""
import sys

import numpy as np

import flag_pipeline_fit as P
import trace_profile as TP


def robust_white(x, axis=0):
    d = np.diff(x, axis=axis)
    return 1.4826*np.median(np.abs(d - np.median(d, axis=axis, keepdims=True)), axis=axis)/np.sqrt(2)


def main(v):
    R = np.load(P.OUT/v/'zcalr_rates.npy', mmap_mode='r')            # (nb, rows, 512)
    nb, nr, nc = R.shape
    med = np.zeros((nr, nc)); V = np.zeros((nr, nc)); C = np.zeros((nc, nr, nr))
    for c0 in range(0, nc, 64):                                      # by column chunks: memory
        x = np.asarray(R[:, :, c0:c0 + 64], dtype=float)
        med[:, c0:c0 + 64] = np.median(x, 0)
        V[:, c0:c0 + 64] = robust_white(x)**2
        d = np.diff(x, axis=0)/np.sqrt(2)                            # (nb-1, rows, cols): transit and trends cancel
        d = d - np.median(d, 0)
        sd = 1.4826*np.median(np.abs(d), 0)
        d = np.clip(d, -5*sd, 5*sd)                                  # cosmic-ray-like outliers
        C[c0:c0 + 64] = np.einsum('trc,tsc->crs', d, d)/len(d)
    V = np.maximum(V, 1e-6*np.nanmax(V))
    _, prof, par = TP.profile_edges(med, np.ones((1, nr, nc), bool))
    fitted = np.isfinite(prof).all(0)
    prof = np.where(fitted[None], np.clip(prof, 0, None), np.clip(med, 0, None))
    out_w = {}
    # row covariance (rows share noise: trace jitter and charge moving between rows anti-correlate neighbours, which the
    # plain sum cancels); shrunk 10 % towards its diagonal; w = C^-1 P (generalised least squares)
    wc = np.zeros((nr, nc))
    for j in range(nc):
        Cj = C[j]
        if not np.isfinite(Cj).all() or np.trace(Cj) <= 0:
            continue
        Cs = 0.9*Cj + 0.1*np.diag(np.diag(Cj)) + 1e-9*np.trace(Cj)*np.eye(nr)
        wc[:, j] = np.linalg.solve(Cs, prof[:, j])
    out_w['cov'] = wc*(prof.sum(0)/np.where(np.abs((wc*prof).sum(0)) > 0, (wc*prof).sum(0), 1))[None]
    for name, Pm_ in (('fit', prof), ('median', np.clip(med, 0, None))):
        w = Pm_/V
        w = w*(Pm_.sum(0)/np.maximum((w*Pm_).sum(0), 1e-30))[None]
        out_w[name] = w
    fsum = np.zeros((nb, nc)); fopt = {k: np.zeros((nb, nc)) for k in out_w}
    for c0 in range(0, nc, 64):
        x = np.asarray(R[:, :, c0:c0 + 64], dtype=float)
        fsum[:, c0:c0 + 64] = x.sum(1)
        for k in out_w:
            fopt[k][:, c0:c0 + 64] = (x*out_w[k][None, :, c0:c0 + 64]).sum(1)
    Pm, W = prof, out_w['fit']
    zc = np.load(P.OUT/v/'zcal_scheme.npz')
    chk = np.nanmax(np.abs(fsum - zc['flux'])/np.maximum(np.abs(zc['flux']), 1))
    sw_sum, sw_opt, sw_med = robust_white(fsum), robust_white(fopt['fit']), robust_white(fopt['median'])
    sw_cov = robust_white(fopt['cov'])
    z = np.load(P.OUT/v/'extract.npz')
    wl = z['wl']
    lit = med.sum(0) > 50
    out = [f'{v}: optimal extraction over rows; rates {nb} blocks x {nr} rows; plain sum = zcal flux to {chk:.1e}; '
           f'profile fitted in {fitted[lit].sum()} of {lit.sum()} lit columns']
    out.append('  wavelength   columns  block-to-block scatter: sum -> weighted (fitted profile), ratio [16-84 %]; '
               'ratio with the median profile; with the row covariance [16-84 %]; light per block (DN)')
    for lo, hi in [(0.6, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 4.5), (4.5, 5.0), (5.0, 5.5)]:
        s = lit & (wl >= lo) & (wl < hi)
        if s.sum() < 3:
            continue
        r = sw_opt[s]/sw_sum[s]
        out.append(f'  {lo:.1f}-{hi:.1f} um   {s.sum():4d}     {np.median(sw_sum[s]):8.1f} -> {np.median(sw_opt[s]):8.1f}  '
                   f'({np.median(r):.3f} [{np.percentile(r, 16):.2f}-{np.percentile(r, 84):.2f}])   '
                   f'{np.median(sw_med[s]/sw_sum[s]):.3f}   {np.median(sw_cov[s]/sw_sum[s]):.3f} '
                   f'[{np.percentile(sw_cov[s]/sw_sum[s], 16):.2f}-{np.percentile(sw_cov[s]/sw_sum[s], 84):.2f}]   '
                   f'{np.median(med.sum(0)[s]):9.0f}')
    txt = '\n'.join(out)
    print(txt)
    (P.OUT/v/'opt_extract.txt').write_text(txt + '\n')
    np.savez(P.OUT/v/'zopt_scheme.npz', flux=fopt['cov'].astype(np.float32), flux_diag=fopt['fit'].astype(np.float32),
             flux_median=fopt['median'].astype(np.float32), w_cov=out_w['cov'].astype(np.float32),
             par=par.astype(np.float32), var=zc['var'], cols=np.arange(nc),
             w=W.astype(np.float32), prof=Pm.astype(np.float32), vpix=V.astype(np.float32),
             scatter_sum=sw_sum.astype(np.float32), scatter_opt=sw_opt.astype(np.float32))


if __name__ == '__main__':
    for v_ in sys.argv[1:]:
        main(v_)
