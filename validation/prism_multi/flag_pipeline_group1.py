"""WASP-39 b: where does the saturated region's depth deficit against SOSS come from? Depth of each touched 3-column
box from each group difference alone (response curve applied, no flags), against NIRISS SOSS (same orbit, PRISM line
profile, wasp39_juliet.py), next to the two pipeline steps.

Depths per group difference come from a linear regression of the box light curve on [1, x, exp(-t/tau), transit
shape] with the white-light transit (flag_pipeline_fit), scaled to the emcee depths of the untouched boxes over
2.0-2.8 um; SOSS is offset to the pipeline over the same range.
Caveat (2026-12-14): that single scale ignores how limb darkening changes the regression depth with wavelength, so the
absolute per-group offsets are biased in the blue (about +500 ppm at 0.7 um). flag_pipeline_levels.py measures each group
difference against the pipeline's own light curve in the same bin instead; use that for per-group depths.
  python prism_multi/flag_pipeline_group1.py
Output: runs/prism_multi/pipeline/wasp39/group1.txt, group1.png
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import flag_pipeline_fit as P  # noqa: E402
import flag_pipeline_plots as FP  # noqa: E402
import flow_law as FL  # noqa: E402
import spill_flag_test as SF  # noqa: E402
import transit_test_bestmodel as TB  # noqa: E402

V = 'wasp39'


def main():
    D = P.load(V)
    z = np.load(P.OUT/V/'extract.npz')
    bc, bad = z['bc'], z['bad']
    W = np.load(P.OUT/V/'white_mcmc.npz')
    wp = json.loads(str(W['par']))
    sel = W['sel']
    keep = ~D['drop'][bc]
    Q = []
    for f in SF.block_files(V):
        zz = np.load(f)
        R = (zz['blk'] - zz['bgblk'][:, :, None])[:, :, FL.RW]
        X = TB.fix(FL.level_of(R, 1), bad[None, None]).astype(np.float32)
        dq = np.diff(SF.resp(SF.TH_M2, X), axis=1).sum(2)                 # (nb, K, 512) curve only, no flows
        Q.append((dq[..., bc]*keep[None, None]).sum(-1))
        del R, X, dq
    Q = np.concatenate(Q)[sel]                                            # (nb, K, nbox)
    M = P.Model(D['t'][sel], D['th'][sel], D['texp'], P.target(V)['per'], 'explin')
    shape = 1 - M.transit(wp)
    shape = shape/shape.max()
    A = np.stack([np.ones_like(M.x), M.x, np.exp(-M.th/wp['tau']), shape], -1)
    K = Q.shape[1]
    dk = np.full((K, Q.shape[2]), np.nan)
    for j in range(Q.shape[2]):
        for k in range(K):
            y = Q[:, k, j]/np.median(Q[:, k, j])
            p, *_ = np.linalg.lstsq(A, y, rcond=None)
            dk[k, j] = -p[-1]/p[0]
    S = FP.spectra(V, D, FP.fits_table(V))
    wl = D['wlb']
    u = (wl > 2.0) & (wl < 2.8) & np.isfinite(S['box'][:, 0]) & D['good']
    scale = np.median(S['box'][u, 0]/dk[0, u])
    ref = FP.soss_reference()
    so = np.interp(wl, ref[0], ref[1])
    off = np.median(S['box'][u, 0] - so[u])
    aff = np.where(D['aff'] & D['good'])[0]
    nk = (~z['fl']).sum(0)
    nbox = nk[:, bc].min((0, 2))
    lines = [f'WASP-39 b, touched boxes: depth - (SOSS + {off:+.0f} ppm), ppm; group differences kept by the current step;'
             f' depth from each group difference alone (curve applied, scaled by {scale:.4f})',
             '  box   wl     kept  current   new    gd1    gd2    gd3    gd4']
    for j in aff:
        r = so[j] + off
        lines.append(f'  {j:3d} {wl[j]:.3f}   {nbox[j]}   {S["box"][j, 0] - r:+6.0f} {S["grow"][j, 0] - r:+6.0f}  '
                     + ' '.join(f'{dk[k, j]*scale - r:+6.0f}' for k in range(K)))
    txt = '\n'.join(lines)
    print(txt)
    (P.OUT/V/'group1.txt').write_text(txt + '\n')
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.axhline(0, color='0.3', lw=0.8)
    e = 0.5*(S['box'][:, 1] + S['box'][:, 2])
    m = D['good'] & (wl < 2.9)
    ax.errorbar(wl[m] - 0.004, S['box'][m, 0] - so[m] - off, yerr=e[m], fmt='o', ms=3, lw=0.7, color=FP.COL['box'],
                label=FP.LAB['box'])
    ax.errorbar(wl[m] + 0.004, S['grow'][m, 0] - so[m] - off, yerr=0.5*(S['grow'][m, 1] + S['grow'][m, 2]), fmt='o',
                ms=3, lw=0.7, color=FP.COL['grow'], label=FP.LAB['grow'])
    ax.plot(wl[aff], dk[0, aff]*scale - so[aff] - off, 'k^', ms=5, mfc='none',
            label='first group difference alone, response curve applied')
    for j in aff:
        ax.axvspan(wl[j] - 0.015, wl[j] + 0.015, color='0.88', lw=0, zorder=0)
    ax.set_xlim(0.6, 2.9)
    ax.set_ylim(-2500, 1200)
    ax.set_xlabel('wavelength (um)')
    ax.set_ylabel('PRISM - SOSS (ppm)')
    ax.set_title('WASP-39 b: PRISM minus NIRISS SOSS (offset matched over 2.0-2.8 um); grey: bins the flag step touches',
                 fontsize=9)
    ax.legend(fontsize=7, loc='lower right')
    fig.tight_layout()
    fig.savefig(P.OUT/V/'group1.png', dpi=130)


if __name__ == '__main__':
    main()
