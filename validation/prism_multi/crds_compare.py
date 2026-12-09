"""Goodness of fit of the best star-trained model against the CRDS linearity references, on the same group differences.

Models (rate F profiled per pixel in every case, same GLS noise model, validity and pixels as joint_light_share.py):
  CRDS 0022            the per-pixel CRDS 0022 polynomial as the response (Q = sum c_m X^m / c_1), no charge flow
  CRDS 0024            the same with the SUB512 ground file 0024
  CRDS 0022 + flow     CRDS 0022 response fixed, our wells + coupling (1 and 2 rows, profile edge light) fitted
  a x CRDS 0022 + flow the same with a free amplitude on the CRDS non-linearity
  ours                 star-trained common curve + wells + coupling (held-out 0.00246)
  ours + per-pixel u   plus each pixel's own linear term d_p u, prior 0.5 x the CRDS 0022 spread (held-out 0.00153)
Every visit is scored out of sample: A visits with the fit on B, B visits with the fit on A (split_pixel_scales.py);
TRAPPIST-1 and WASP-39 also with the usual held-out fit.
Figures (prism_multi/doc/box_conservation/):
  crds_compare_chi.png      chi2/n per visit and model
  crds_compare_level.png    fractional misfit of the group difference against level, bright pixels
  crds_compare_curve.png    response Q/X - 1 against level: ours (common + per-pixel spread) and CRDS (median, spread)
  crds_compare_gdiff_<v>.png group differences of the peak pixel and +-2 rows, models and residuals
  python prism_multi/crds_compare.py   (from validation/)
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                       # noqa: E402
import numpy as np                                                    # noqa: E402
from astropy.io import fits                                           # noqa: E402

import flow_law as FL                                                 # noqa: E402
import joint_depletion as JD                                          # noqa: E402
import joint_light_share as LS                                        # noqa: E402
import joint_profile_edges as PE                                      # noqa: E402
import joint_reach as JR                                              # noqa: E402
import joint_shared_law as SL                                         # noqa: E402
import pixel_shape as PS                                              # noqa: E402

OUT = Path('runs/prism_multi/diff')
DOC = Path('prism_multi/doc/box_conservation')
REF = PS.REF
C22, C24 = JR.NP, JR.NP + 1
NP = JR.NP + 2
FLOW = [c for c in LS.BASE if c not in SL.C_CUR]
MODELS = [('crds22', 'CRDS 0022, no flow', '#8c8c8c', '--'),
          ('crds24', 'CRDS 0024, no flow', '#c7a76c', '--'),
          ('crds22f', 'CRDS 0022 + our flow', '#5b8fd6', '-'),
          ('crds22af', 'a x CRDS 0022 + our flow', '#1f4e9c', '-'),
          ('ours', 'ours: star curve + flow', '#e07b39', '-'),
          ('pix', 'ours + per-pixel u term', '#b8202f', '-')]


def crds_Q(f, off):
    """CRDS non-linearity Q - X (DN) as a function, per pixel of the 24 x 512 array; bad pixels get the median."""
    c = fits.getdata(REF/f'jwst_nirspec_linearity_{f}.fits', 'COEFFS').astype(float)[:, off + FL.RW, 1024:1536]
    c = c/c[1:2]
    bad = ~np.all(np.isfinite(c), 0)
    med = np.nanmedian(c[:, 4:20, 40:470].reshape(c.shape[0], -1), 1)
    c[:, bad] = med[:, None]
    return lambda X: sum(c[m]*X**m for m in range(2, len(c))), c


Q22, CO22 = crds_Q('0022', 958)
Q24, CO24 = crds_Q('0024', 64)


def raw_columns(P):
    dX, cols = PE.columns(P, 'profile')
    cols = cols + JR.extra_columns(P, P['X'])
    X = P['X']
    return dX, cols + [-np.diff(Q22(X), axis=0), -np.diff(Q24(X), axis=0)]


def design(P):
    dX, cols = raw_columns(P)
    D = SL.whiten_ids(P, dX, cols)
    B = np.column_stack([D['y'], D['A']])
    D['G'] = B.T @ B
    D['n'] = len(D['y'])
    return D


def e(i):
    o = np.zeros(NP)
    o[i] = 1
    return o


def fit_all(data, tr, gcoef):
    G = SL.gsum([data[v] for v in tr])[0]
    th = {'crds22': e(C22), 'crds24': e(C24)}
    th['crds22f'] = e(C22) + SL.T_of(NP, FLOW) @ SL.fitG(G, SL.T_of(NP, FLOW), e(C22))[0]
    T = SL.T_of(NP, FLOW + [C22])
    th['crds22af'] = T @ SL.fitG(G, T, np.zeros(NP))[0]
    T = SL.T_of(NP, LS.BASE)
    th['ours'] = T @ SL.fitG(G, T, np.zeros(NP))[0]
    q, dp = PS.solve(data, tr, T, gcoef, 0.5)
    th['pix'] = T @ q
    return th, dp


def score(d, th, dp=None, gcoef=None):
    res = d['y'] - d['A'] @ th
    if dp is not None:
        res = res - dp[d['pid']]*(d['A'][:, SL.C_CUR] @ gcoef)
    return (res**2).mean()


def predict(dX, cols, ok, th, gcoef=None, dpix=None):
    corr = sum(t*c for t, c in zip(th, cols) if t != 0)
    if dpix is not None:
        corr = corr + dpix.reshape(24, 512)[None]*sum(g*cols[i] for g, i in zip(gcoef, SL.C_CUR) if g != 0)
    F = ((dX - corr)*ok).sum(0)/np.maximum(ok.sum(0), 1)
    return F[None] + corr, F


def main():
    vf = FL.visit_files()
    vis = sorted(vf)
    gcoef = np.load(OUT/'pixel_shape.npz')['shape_u']
    data = {}
    for v in vis:
        data[v] = design(JD.prepare(v, vf))
        print(v, flush=True)
    istr = [v for v in vis if not v.startswith(JD.HELD)]
    iste = [v for v in vis if v.startswith(JD.HELD)]
    z = np.load(OUT/'split_pixel_scales.npz')
    A, B = list(z['A']), list(z['B'])
    fits_ = {'held-out': fit_all(data, istr, gcoef), 'A': fit_all(data, A, gcoef), 'B': fit_all(data, B, gcoef),
             'all': fit_all(data, vis, gcoef)}
    lines = ['chi2/n of the prediction; columns: models; rows: visits (fit on the other half) and the pooled splits']
    lines.append(f'{"":28s}' + ''.join(f'{k:>10s}' for k, *_ in MODELS))
    chi = {}
    for v in vis:
        th, dp = fits_['B' if v in A else 'A']
        chi[v] = [score(data[v], th[k], dp if k == 'pix' else None, gcoef) for k, *_ in MODELS]
        lines.append(f'{v:28s}' + ''.join(f'{x:10.5f}' for x in chi[v]))
    for name, tr, te in (('held-out (TRAPPIST-1+WASP-39)', 'held-out', iste), ('A->B', 'A', B), ('B->A', 'B', A)):
        th, dp = fits_[tr]
        n = sum(data[v]['n'] for v in te)
        s = [sum(score(data[v], th[k], dp if k == 'pix' else None, gcoef)*data[v]['n'] for v in te)/n
             for k, *_ in MODELS]
        lines.append(f'{name:28s}' + ''.join(f'{x:10.5f}' for x in s))
    for k in ('held-out', 'all'):
        lines.append(f'a (CRDS 0022 amplitude) fitted on {k}: {fits_[k][0]["crds22af"][C22]:.3f}')
    print('\n'.join(lines))
    (OUT/'crds_compare.txt').write_text('\n'.join(lines) + '\n')
    np.savez(OUT/'crds_compare.npz', **{f'{s}_{k}': t for s, (th, _) in fits_.items() for k, t in th.items()},
             **{f'dp_{s}': dp for s, (_, dp) in fits_.items()}, gcoef=gcoef,
             vis=np.array(vis), chi=np.array([chi[v] for v in vis]), A=np.array(A))
    del data


if __name__ == '__main__':
    main()
