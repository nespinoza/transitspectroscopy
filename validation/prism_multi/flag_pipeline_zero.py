"""Does the zero group close the gap to November? WASP-39 b against NIRISS SOSS.

Intuition. The pipeline measures light from group differences only. A pixel flagged from its second group difference
gives one group difference, read where the response is steepest (WASP-39's brightest pixels: 28 to 50 kDN). The charge
collected between the reset and the first read (the zero group) is as much light again, read where the response is
gentlest (0 to 28 kDN). November's column sums used the reset as a zero point and gained 15-45 %. With recorded levels
(raw - superbias - background rows, counted from the reset) the zero group is simply R0.

Variants, curve only (no flows), masks as in the pipeline (set once from the median ramp):
  box / grow                   group differences only (= flag_pipeline_levels.py recorded|box, recorded|grow)
  box + zero / grow + zero     each pixel's rate is the mean of its zero group and its kept group differences; a pixel
                               flagged from the first group difference keeps only its zero group
  zero alone                   the zero group of the bright pixels only
The zero group enters only where the median ramp's R0 exceeds R0MIN (5 kDN): there the 9-18 DN static bias offset is
below 0.4 % of it and moves a box depth by a few ppm at most; fainter pixels keep group differences only.
Depths: ratio light curves against the pipeline box (as flag_pipeline_levels.py: ratio_depth, emcee scale per box).
Scores against SOSS (offset matched over 2.0-2.8 um): scatter about a cubic over 0.86-2.06 um in 0.04 and 0.2 um bins,
weighted by the pipeline box errors (the zero-group variants' own errors are smaller), and the correlation with
November's per-column slope factor (runs/prism_multi/brainstorm/wasp39_kappa.npz).
  python prism_multi/flag_pipeline_zero.py [visit]
Output: runs/prism_multi/pipeline/<visit>/zero.txt, zero.npz; box-sum cache zero_flux.npz (delete it to recompute)
"""
import sys

import numpy as np

import flag_pipeline as FPL
import flag_pipeline_fit as P
import flag_pipeline_levels as LV
import flag_pipeline_plots as FP
import flow_law as FL
import spill_flag_test as SF
import transit_test_bestmodel as TB

R0MIN = 5e3
VARIANTS = ('box', 'grow', 'box + zero', 'grow + zero', 'zero alone')


def rates0(dY, Z, flag, use0):
    """(nb, R, C): mean of the zero group (where use0) and the unflagged group differences. A pixel with neither (all its
    group differences flagged, too faint for its zero group) is left out of the sum. It must not fall back to its first
    group difference as flag_pipeline.rates does: next to a source that keeps only its zero group, that group difference
    holds the source's spill, which the box sum then counts once without its loss (+700-870 ppm at 1.19-1.24 um)"""
    keep = ~flag
    return ((dY*keep[None]).sum(1) + Z*use0[None])/np.maximum(keep.sum(0) + use0, 1)[None]


def binned(wl, r, e, edges):
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (wl >= a) & (wl < b) & np.isfinite(r) & np.isfinite(e) & (e > 0)
        if m.sum():
            w = 1/e[m]**2
            out.append(((a + b)/2, (r[m]*w).sum()/w.sum(), np.sqrt(1/w.sum())))
    return np.array(out)


def main(v):
    z = np.load(P.OUT/v/'extract.npz')
    bad, bc, Xmed = z['bad'], z['bc'], z['Xmed']
    assert FL.LEVELS == 'recorded'
    files = SF.block_files(v)
    M, fl, _ = FPL.masks(Xmed)
    use0 = Xmed[0] > R0MIN
    print(f'{v}: zero group used in {use0.sum()} pixels (R0 > {R0MIN/1e3:.0f} kDN); pixels flagged from the first group '
          f'difference {int(fl[0].sum())}', flush=True)
    cache = P.OUT/v/'zero_flux.npz'
    flux = {k: [] for k in VARIANTS}
    for i, f in enumerate([] if cache.exists() else files):
        zz = np.load(f)
        R = (zz['blk'] - zz['bgblk'][:, :, None])[:, :, FL.RW]
        X = TB.fix(FL.level_of(R, 1), bad[None, None]).astype(np.float32)
        del R
        Y = SF.resp(SF.TH_M2, X)
        del X
        dY = np.diff(Y, axis=1).astype(np.float32)
        Zg = Y[:, 0].astype(np.float32)                                # the zero group: resp(R0) - resp(0)
        del Y
        for s in ('box', 'grow'):
            flux[s].append(FPL.rates(dY, M[s]).sum(1))
            flux[s + ' + zero'].append(rates0(dY, Zg, M[s], use0).sum(1))
        flux['zero alone'].append((Zg*use0[None]).sum(1))
        del dY, Zg
        print(f'  segment {i + 1}/{len(files)}', flush=True)
    if cache.exists():
        flux = dict(np.load(cache))
    else:
        flux = {k: np.concatenate(x) for k, x in flux.items()}
        np.savez(cache, **flux)
    D = P.load(v)
    F = {k: LV.boxes(x, bc, D['drop'], D['patch']) for k, x in flux.items()}
    A, sel = P.ratio_design(v, D)
    S = FP.spectra(v, D, FP.fits_table(v))
    wl, good = D['wlb'], D['good']
    ref_lc = D['F']['box'][sel]
    scale = np.full(len(wl), np.nan)
    dep = {k: np.full(len(wl), np.nan) for k in VARIANTS}
    for j in np.where(good)[0]:
        scale[j] = S['box'][j, 0]/P.ratio_depth(ref_lc[:, j], A)[0]
        for k in VARIANTS:
            if np.all(np.isfinite(F[k][sel, j])) and np.median(F[k][sel, j]) > 0:
                dep[k][j] = S['box'][j, 0] + P.ratio_depth(F[k][sel, j]/ref_lc[:, j], A)[0]*scale[j]
    dep['pipeline box (curve + flows)'] = S['box'][:, 0]
    dep['pipeline new step (curve + flows)'] = S['grow'][:, 0]
    allk = ['pipeline box (curve + flows)', 'pipeline new step (curve + flows)'] + list(VARIANTS)
    aff = good & D['aff']
    e = 0.5*(S['box'][:, 1] + S['box'][:, 2])
    lines = [f'{v}: the zero group (reset to first read) added to the group differences; curve only unless marked; '
             f'R0 > {R0MIN/1e3:.0f} kDN']
    ref = FP.soss_reference() if v.startswith('wasp39') else None
    if ref is not None:
        so = np.interp(wl, ref[0], ref[1])
        u = good & (wl > 2.0) & (wl < 2.8)
        K = np.load('runs/prism_multi/brainstorm/wasp39_kappa.npz')
        kap = np.full(512, np.nan)
        kap[K['wasp39_cols']] = K['wasp39_k']
        kb = np.array([np.nanmean(kap[c]) for c in bc])
        nov = good & (wl >= 0.86) & (wl < 2.06)
        lines.append('depth - SOSS (offset over 2.0-2.8 um per variant), ppm; scatter about a cubic over 0.86-2.06 um '
                     '(November: 74-82 / 17-29 with zero point + per-column slope factor; 192-194 / 69-71 without factor)')
        lines.append(f'  {"variant":36s} offset touched mean 1.0-1.45 um  0.04 um (exp)  0.2 um (exp)  r(kappa) '
                     f'left after kappa')
        off0 = np.median(dep['pipeline box (curve + flows)'][u] - so[u])
        offs = {}
        for k in allk:
            uk = u & np.isfinite(dep[k])
            offs[k] = np.median(dep[k][uk] - so[uk]) if uk.sum() >= 5 else off0     # 'zero alone': too faint there
            off = offs[k]
            r = dep[k] - so - off
            cells = []
            for width in (0.04, 0.2):
                bb = binned(wl[nov], r[nov], e[nov], np.arange(0.86, 2.0601, width))
                c = np.polyfit(bb[:, 0], bb[:, 1], 3, w=1/bb[:, 2])
                cells.append(f'{np.std(bb[:, 1] - np.polyval(c, bb[:, 0])):5.0f} ({np.sqrt(np.mean(bb[:, 2]**2)):3.0f})')
            m = aff & np.isfinite(kb) & np.isfinite(r)
            x = wl[m]
            ra = r[m] - np.polyval(np.polyfit(x, r[m], 3), x)
            ka = kb[m] - np.polyval(np.polyfit(x, kb[m], 3), x)
            cc = np.corrcoef(ra, ka)[0, 1]
            left = np.std(ra - np.polyfit(ka, ra, 1)[0]*ka)
            hot = aff & (wl > 1.0) & (wl < 1.45)
            lines.append(f'  {k:36s} {off:+5.0f} {np.nanmean(r[aff]):+8.0f} {np.nanmean(r[hot]):+10.0f}   {cells[0]}  '
                         f'{cells[1]}   {cc:+.2f}   {left:4.0f}')
        lines.append('per touched box, depth - SOSS - offset (ppm):')
        lines.append('   wl    ' + ' '.join(f'{k[:13]:>13s}' for k in allk))
        for j in np.where(aff)[0]:
            lines.append(f'  {wl[j]:.3f} ' + ' '.join(f'{dep[k][j] - so[j] - offs[k]:+13.0f}' for k in allk))
    else:
        lines.append('depth(variant) - depth(pipeline box), ppm, touched boxes:')
        for j in np.where(aff)[0]:
            lines.append(f'  {wl[j]:.3f} ' + ' '.join(f'{k}: {dep[k][j] - S["box"][j, 0]:+.0f}' for k in VARIANTS))
    txt = '\n'.join(lines)
    print(txt)
    (P.OUT/v/'zero.txt').write_text(txt + '\n')
    np.savez(P.OUT/v/'zero.npz', wl=wl, good=good, aff=aff, use0=use0, **{f'dep|{k}': dep[k] for k in allk})


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'wasp39')
