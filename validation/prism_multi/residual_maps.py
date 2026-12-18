"""2-D residual maps, one panel per group difference, on a held-out TRAPPIST-1 visit: CRDS vs our current best model.

  CRDS   the SUB512 linearity 0024 (per pixel, as the pipeline applies it), then a constant rate per pixel:
         dX_k = F_p - [Q(X_k+1) - Q(X_k)], Q = CRDS non-linearity; no charge flow.
  ours   fill_onset full model + row and column drift (direction_test M2), pixel screen, iterative 10 sigma clip,
         trained on all non-held visits without WASP-103 (robust_fit), 50 kDN ceiling, filled validity.
Both use the same valid group differences and pixels (JD.prepare) and profile each pixel's light the same way
(GLS: read noise + shot noise, as in the fit). Shown: model - data, % of the pixel's own light, or (argument sigma) in units of the noise of one group difference.
  PRISM_ARCHIVE=1 python prism_multi/residual_maps.py [visit]     (from validation/, PYTHONPATH=prism_multi)
Output: prism_multi/doc/archive/residual_maps_<visit>.png, runs/prism_multi/diff/residual_maps_theta.npz
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                       # noqa: E402
import numpy as np                                                    # noqa: E402
from astropy.io import fits                                           # noqa: E402

import direction_test as DT                                           # noqa: E402
import fill_onset as FO                                               # noqa: E402
import flow_law as FL                                                 # noqa: E402
import joint_depletion as JD                                          # noqa: E402
import joint_shared_law as SL                                         # noqa: E402
import robust_fit as RF                                               # noqa: E402

REF = Path.home()/'crds_cache/references/jwst/nirspec'
THF = Path('runs/prism_multi/diff/residual_maps_theta.npz')
PIXF = Path('runs/prism_multi/diff/pixel_response_fit.npz')   # per-pixel response (pixel_response_fit.py), if present
PIXCFG = '+ per-pixel u^1..3, sigma 0.1'


def crds_Q():
    c = fits.getdata(REF/'jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)[:, 64 + FL.RW, 1024:1536]
    c = c/c[1:2]
    bad = ~np.all(np.isfinite(c), 0)
    med = np.nanmedian(c[:, 4:20, 40:470].reshape(c.shape[0], -1), 1)
    c[:, bad] = med[:, None]
    return lambda X: sum(c[m]*X**m for m in range(2, len(c)))


def profile(r, ok, F):
    """GLS light per pixel from residual-before-light r (ng-1, ny, nx), with the fit's noise model."""
    out = np.full(r.shape[1:], np.nan)
    nk = ok.sum(0)
    for n in np.unique(nk[nk >= 2]):
        m = nk == n
        V = np.moveaxis(r[:n][:, m], 0, 1)                   # valid groups are the first n (validity is a prefix)
        S = np.zeros((m.sum(), n, n))
        i = np.arange(n)
        S[:, i, i] = np.maximum(F[m], 0)[:, None]/JD.GAIN + 2*JD.RN**2
        S[:, i[:-1], i[1:]] = S[:, i[1:], i[:-1]] = -JD.RN**2
        w = np.linalg.solve(S, np.ones((m.sum(), n, 1)))[..., 0]
        out[m] = (w*V).sum(1)/w.sum(1)
    return out


def theta():
    if THF.exists():
        return np.load(THF)['theta']
    vf = FL.visit_files()
    RF.build(vf, FL.BAD)
    held = [v for v in vf if v.startswith(JD.HELD)]
    train = [v for v in vf if v not in held and not v.startswith('wasp103')]
    M2 = SL.C_CUR[:4] + FO.FLOW + FO.C_OR + FO.C_OC + DT.D_ROW + DT.D_COL
    th, *_ = RF.fit(FL.BAD, train, SL.T_of(DT.NP, M2), True, k=10.0, maxit=15)
    np.savez(THF, theta=th)
    return th


def main():
    args = [a for a in sys.argv[1:] if a != "sigma"]
    SIG = "sigma" in sys.argv
    v = args[0] if args else "trappist1_1331o001"
    th = theta()
    vf = FL.visit_files()
    P = JD.prepare(v, vf)
    nint = FL.levels(v, vf)[1]          # the ramp is a median over nint integrations: noise 1.2533/sqrt(nint) of one
    dX, cols = FO.raw_columns(P)
    cols = cols + DT.drift_columns(P['X'], P['F'])
    ok = P['ok']
    corr = sum(t*c for t, c in zip(th, cols) if t != 0)
    Q = crds_Q()
    corrC = -np.diff(Q(P['X']), axis=0)
    models = [('CRDS 0024 linearity + rate per pixel', corrC), ('ours: best model (drift, screen, 10σ clip)', corr)]
    if PIXF.exists() and f'd|{PIXCFG}' in np.load(PIXF).files:
        z = np.load(PIXF)
        thP, d = z[f'theta|{PIXCFG}'], z[f'd|{PIXCFG}']
        corrP = sum(t*c for t, c in zip(thP, cols) if t != 0)
        corrP = corrP + sum(d[:, s].reshape(P['F'].shape)[None]*cols[s] for s in range(d.shape[1]))
        models.append((f'ours + per-pixel response ({PIXCFG.split("+ per-pixel ")[1]})', corrP))
    res = {}
    for name, c in models:
        F = profile(dX - c, ok, P['F'])
        norm = 1.2533*np.sqrt((np.maximum(F, 0)/JD.GAIN + 2*JD.RN**2)/nint) if SIG else np.maximum(F, 1)/100
        res[name] = np.where(ok, (F[None] + c - dX)/norm[None], np.nan)
    ng = dX.shape[0]
    lit = np.nonzero(P['sel'].any(0))[0]
    c0, c1 = lit.min(), lit.max()
    rows = np.nonzero(P['sel'].any(1))[0]
    r0, r1 = rows.min(), rows.max()
    Xm = 0.5*(P['X'][1:] + P['X'][:-1])
    fig, axs = plt.subplots(ng, len(res), figsize=(8.5*len(res), 1.25*ng + 1.2), sharex=True, sharey=True, squeeze=False)
    cm = plt.get_cmap('RdBu_r').copy()
    cm.set_bad('0.85')
    lim = 30.0 if SIG else 2.0
    U = "σ" if SIG else "%"
    for j, (name, R) in enumerate(res.items()):
        for k in range(ng):
            ax = axs[k, j]
            im = ax.imshow(R[k, r0:r1 + 1, c0:c1 + 1], origin='lower', aspect='auto', cmap=cm, vmin=-lim, vmax=lim,
                           extent=(c0 - .5, c1 + .5, r0 + FL.RW[0] - .5, r1 + FL.RW[0] + .5), interpolation='nearest')
            m = ok[k] & (P['F'] > 300)
            rms = np.sqrt(np.nanmean(R[k][m]**2))
            top = np.nanmax(np.where(ok[k], Xm[k], np.nan))/1e3
            ax.set_title(f'{name if k == 0 else ""}{chr(10) if k == 0 else ""}group difference {k + 1}-{k + 2}: '
                         f'RMS {rms:.2f} {U} (pixels > 300 DN/group), {ok[k].sum()} valid, mid level up to {top:.0f} kDN',
                         fontsize=8, loc='left')
            if j == 0:
                ax.set_ylabel('row')
    for ax in axs[-1]:
        ax.set_xlabel('column')
    cb = fig.colorbar(im, ax=axs, orientation='vertical', fraction=0.015, pad=0.01)
    cb.set_label(('model − data, noise σ of the median ramp' if SIG else 'model − data, % of own light') + ' (grey: not valid / not fitted)')
    fig.suptitle(f'{v} (held out): residuals per group difference: ' + ' | '.join(res), fontsize=11)
    out = Path(f'prism_multi/doc/archive/residual_maps_{v}{"_sigma" if SIG else ""}.png')
    fig.savefig(out, dpi=110, bbox_inches='tight')
    for name, R in res.items():
        m = ok & (P['F'] > 300)[None]
        print(name, f'RMS per group {U}:', np.round([np.sqrt(np.nanmean(R[k][m[k]]**2)) for k in range(ng)], 3))
    print(out)


if __name__ == '__main__':
    FL.ARCH_EXCLUDE = ('vhs1256b_03375',)
    FL.validity = FO.validity_filled
    FL.LFILL = 50e3
    main()
