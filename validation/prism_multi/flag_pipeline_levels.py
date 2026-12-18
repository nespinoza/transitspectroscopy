"""Is WASP-39 b's deficit against SOSS caused by the level convention?

Intuition. The response curve and the 50 kDN flags act on a pixel's level. The star-trained model rebuilds that
level from group differences, X = R - R0 + (R1 - R0): it assumes the first read holds one group difference of charge.
In faint pixels that is true to <1 %. In WASP-39's brightest pixels the first read holds 13-25 % more than the next
group difference does (the pixel is already compressing between reads 0 and 1), so X sits 2-5.5 kDN below the recorded
level R (raw - superbias - background rows). The curve is then read too low, which under-corrects more in the brighter
out-of-transit blocks than in transit, so depths come out too shallow; and the 50 kDN flag sits at 52-55 kDN recorded.

Variants, all curve only (no flows), flags set once from the median ramp of the same levels, box and grow masks:
  shifted   levels X (the pipeline)
  recorded  levels R
  and the two mixed ones (curve on one, flags from the other) to separate the curve from the flags.
For every box: depth(variant) - depth(pipeline box spectrum) from the ratio light curves (flag_pipeline_fit.ratio_depth,
converted to the emcee depth scale per box), added to the emcee depths; and the depth of each group difference alone
in both conventions. WASP-39 is compared with NIRISS SOSS (offset matched over 2.0-2.8 um, per variant).
  python prism_multi/flag_pipeline_levels.py <visit>
  python prism_multi/flag_pipeline_levels.py figure <visit>     (redraw levels.png from levels.npz)
Output: runs/prism_multi/pipeline/<visit>/levels.txt, levels.npz, levels.png
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import flag_pipeline as FPL  # noqa: E402
import flag_pipeline_fit as P  # noqa: E402
import flag_pipeline_plots as FP  # noqa: E402
import flow_law as FL  # noqa: E402
import spill_flag_test as SF  # noqa: E402
import transit_test_bestmodel as TB  # noqa: E402

VARIANTS = ('shifted|box', 'shifted|grow', 'recorded|box', 'recorded|grow', 'recorded curve, shifted flags|box',
            'shifted curve, recorded flags|box')


def boxes(fc, bc, drop, patch):
    """column fluxes (nb, 512) -> box fluxes with the column screen of the pipeline (flag_pipeline_fit.load)"""
    fc = fc.astype(float).copy()
    cols = np.unique(bc.ravel())
    med = np.median(fc, 0)
    for c in np.where(patch.any(0))[0]:
        nbr = [c_ for c_ in cols if 0 < abs(c_ - c) <= 3 and not drop[c_]]
        ref = np.median(fc[:, nbr]/med[nbr][None], 1)*med[c]
        fc[patch[:, c], c] = ref[patch[:, c]]
    keep = ~drop[bc]
    nk = np.maximum(keep.sum(1), 1)
    return (fc[:, bc]*keep[None]).sum(-1)*3/nk[None]


def main(v):
    z = np.load(P.OUT/v/'extract.npz')
    bad, bc = z['bad'], z['bc']
    files = SF.block_files(v)
    Rmed, _ = FL.median_ramp(files)
    Xmed = {'shifted': FL.bad_fix(Rmed - Rmed[:1] + (Rmed[1] - Rmed[0]), FL.dq_bad(files)),
            'recorded': FL.bad_fix(Rmed, FL.dq_bad(files))}
    M, fl = {}, {}
    for k, x in Xmed.items():
        M[k], fl[k], _ = FPL.masks(x)
    K = fl['shifted'].shape[0]
    print(f'{v}: flagged group differences, shifted {fl["shifted"].sum()} ({fl["shifted"].any(0).sum()} px), recorded '
          f'{fl["recorded"].sum()} ({fl["recorded"].any(0).sum()} px); pixels flagged from the first group difference '
          f'(kept anyway): shifted {fl["shifted"][0].sum()}, recorded {fl["recorded"][0].sum()}', flush=True)
    flux = {k: [] for k in VARIANTS}
    Q = {'shifted': [], 'recorded': []}
    for i, f in enumerate(files):
        zz = np.load(f)
        R = (zz['blk'] - zz['bgblk'][:, :, None])[:, :, FL.RW]
        X = {'shifted': TB.fix(R - R[:, :1] + (R[:, 1:2] - R[:, :1]), bad[None, None]).astype(np.float32),
             'recorded': TB.fix(R, bad[None, None]).astype(np.float32)}
        del R
        dY = {k: np.diff(SF.resp(SF.TH_M2, x), axis=1).astype(np.float32) for k, x in X.items()}
        del X
        for k in ('shifted', 'recorded'):
            for s in ('box', 'grow'):
                flux[f'{k}|{s}'].append(FPL.rates(dY[k], M[k][s]).sum(1))
            Q[k].append(dY[k].sum(2))                                          # (nb, K, 512) every group difference
        flux['recorded curve, shifted flags|box'].append(FPL.rates(dY['recorded'], M['shifted']['box']).sum(1))
        flux['shifted curve, recorded flags|box'].append(FPL.rates(dY['shifted'], M['recorded']['box']).sum(1))
        del dY
        print(f'  segment {i + 1}/{len(files)}', flush=True)
    D = P.load(v)
    drop, patch = D['drop'], D['patch']
    F = {k: boxes(np.concatenate(x), bc, drop, patch) for k, x in flux.items()}
    Qb = {k: np.stack([boxes(q[:, j], bc, drop, patch) for j in range(K)], 1)
          for k, q in ((k, np.concatenate(x)) for k, x in Q.items())}            # (nb, K, nbox)
    A, sel = P.ratio_design(v, D)
    S = FP.spectra(v, D, FP.fits_table(v))
    wl, good = D['wlb'], D['good']
    nbx = len(wl)
    ref_lc = D['F']['box'][sel]                                                   # pipeline: curve + flows, box flags
    scale = np.full(nbx, np.nan)
    for j in np.where(good)[0]:
        scale[j] = S['box'][j, 0]/P.ratio_depth(ref_lc[:, j], A)[0]               # emcee depth per regression depth
    dep = {}
    for k in VARIANTS:
        d = np.full(nbx, np.nan)
        for j in np.where(good)[0]:
            d[j] = S['box'][j, 0] + P.ratio_depth(F[k][sel, j]/ref_lc[:, j], A)[0]*scale[j]
        dep[k] = d
    gd = {}
    for k in Qb:
        d = np.full((K, nbx), np.nan)
        for j in np.where(good)[0]:
            for g in range(K):
                if np.all(np.isfinite(Qb[k][sel, g, j])) and np.median(Qb[k][sel, g, j]) > 0:
                    d[g, j] = S['box'][j, 0] + P.ratio_depth(Qb[k][sel, g, j]/ref_lc[:, j], A)[0]*scale[j]
        gd[k] = d
    aff = good & (D['aff'] | np.any(F['recorded|box'] != F['recorded|grow'], 0))
    lines = [f'{v}: levels rebuilt ("shifted", X = R - R0 + (R1 - R0), the pipeline before 2026-12-13) vs recorded '
             f'(R, the pipeline now: flow_law.LEVELS = {FL.LEVELS}); variants curve only, no flows']
    ref = FP.soss_reference() if v.startswith('wasp39') else None
    allk = ['pipeline box (curve + flows)', 'pipeline new step (curve + flows)'] + list(VARIANTS)
    dep['pipeline box (curve + flows)'] = S['box'][:, 0]
    dep['pipeline new step (curve + flows)'] = S['grow'][:, 0]
    if ref is not None:
        so = np.interp(wl, ref[0], ref[1])
        u = good & (wl > 2.0) & (wl < 2.8)
        m = good & (wl < 2.8)
        hot = aff & (wl > 1.0) & (wl < 1.45)
        lines.append('depth - SOSS (offset matched over 2.0-2.8 um per variant), ppm:')
        lines.append(f'  {"variant":38s} offset  touched mean  1.0-1.45 um mean  rms(<2.8 um, all bins)')
        off = {}
        for k in allk:
            off[k] = np.median(dep[k][u] - so[u])
            r = dep[k] - so - off[k]
            lines.append(f'  {k:38s} {off[k]:+6.0f}  {np.nanmean(r[aff]):+8.0f}  {np.nanmean(r[hot]):+12.0f}  '
                         f'{np.nanstd(r[m]):10.0f}')
        lines.append('per touched box, depth - SOSS - offset (ppm):')
        lines.append('   wl    ' + ' '.join(f'{k[:14]:>14s}' for k in allk))
        for j in np.where(aff)[0]:
            lines.append(f'  {wl[j]:.3f} ' + ' '.join(f'{dep[k][j] - so[j] - off[k]:+14.0f}' for k in allk))
        lines.append('each group difference alone (no flags), depth - SOSS - offset of the pipeline box (ppm):')
        lines.append('   wl    ' + ' '.join(f'shift gd{g + 1:d}' for g in range(K)) + '  ' +
                     ' '.join(f' rec gd{g + 1:d}' for g in range(K)))
        o = off['pipeline box (curve + flows)']
        for j in np.where(aff)[0]:
            lines.append(f'  {wl[j]:.3f} ' + ' '.join(f'{gd["shifted"][g, j] - so[j] - o:+8.0f}' for g in range(K)) +
                         '  ' + ' '.join(f'{gd["recorded"][g, j] - so[j] - o:+8.0f}' for g in range(K)))
    else:
        lines.append('depth(variant) - depth(pipeline box), ppm, touched boxes:')
        for j in np.where(aff)[0]:
            lines.append(f'  {wl[j]:.3f} ' + ' '.join(f'{k}: {dep[k][j] - S["box"][j, 0]:+.0f}' for k in VARIANTS))
        brt = good & ~aff
        lines.append('untouched boxes, mean depth(recorded|box) - depth(shifted|box): '
                     f'{np.nanmean(dep["recorded|box"][brt] - dep["shifted|box"][brt]):+.0f} ppm')
    txt = '\n'.join(lines)
    print(txt)
    (P.OUT/v/'levels.txt').write_text(txt + '\n')
    np.savez(P.OUT/v/'levels.npz', wl=wl, good=good, aff=aff, gd_shifted=gd['shifted'], gd_recorded=gd['recorded'],
             **{f'dep|{k}': dep[k] for k in allk})
    if ref is not None:
        figure(v)


def figure(v):
    """levels.png from levels.npz: PRISM - SOSS of the pipeline's current step, and of the first group difference
    alone (curve only, no flags, no flows) on rebuilt and on recorded levels, in the bins with flagged pixels"""
    z = np.load(P.OUT/v/'levels.npz')
    D = P.load(v)
    S = FP.spectra(v, D, FP.fits_table(v))
    wl, good, aff = z['wl'], z['good'], z['aff']
    ref = FP.soss_reference()
    so = np.interp(wl, ref[0], ref[1])
    u = good & (wl > 2.0) & (wl < 2.8)
    pb = z['dep|pipeline box (curve + flows)']
    off = np.median(pb[u] - so[u])
    m = good & (wl < 2.85)
    e = 0.5*(S['box'][:, 1] + S['box'][:, 2])
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.axhline(0, color='0.3', lw=0.8)
    for j in np.where(aff)[0]:
        ax.axvspan(wl[j] - 0.015, wl[j] + 0.015, color='0.9', lw=0, zorder=0)
    ax.errorbar(wl[m], pb[m] - so[m] - off, yerr=e[m], fmt='o', ms=3.5, lw=0.6, color='#0072B2',
                label=f'pipeline, current step ({FL.LEVELS} levels, curve + flows, box flags)')
    ax.plot(wl[aff], z['gd_shifted'][0, aff] - so[aff] - off, 'k^', mfc='none', ms=6,
            label='first group difference alone, rebuilt levels (curve only, no flags, no flows)')
    ax.plot(wl[aff], z['gd_recorded'][0, aff] - so[aff] - off, 'k^', ms=6,
            label='first group difference alone, recorded levels (curve only, no flags, no flows)')
    ax.set_xlim(0.6, 2.85)
    ax.set_xlabel('wavelength (um)')
    ax.set_ylabel('PRISM - SOSS (ppm)')
    ax.set_title(f'{P.target(v)["name"]}: offset to SOSS matched over 2.0-2.8 um; grey: bins with flagged pixels', fontsize=9)
    ax.legend(fontsize=7, loc='lower right')
    fig.tight_layout()
    fig.savefig(P.OUT/v/'levels.png', dpi=130)


if __name__ == '__main__':
    if sys.argv[1:2] == ['figure']:
        figure(sys.argv[2] if len(sys.argv) > 2 else 'wasp39')
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else 'wasp39')
