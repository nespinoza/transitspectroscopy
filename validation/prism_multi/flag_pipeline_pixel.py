"""Does each pixel's own response remove WASP-39 b's per-column zig-zag against NIRISS SOSS?

Intuition. On recorded levels WASP-39's saturated bins still zig-zag by +-300-400 ppm against SOSS, and the pattern
follows November's per-column slope factor (r +0.76). The factor's pattern sits in the brightest pixel of each column
and is fixed to the detector (factor-is-core-pixel). pixel_level_shape.py fits each pixel's departure from the shared
curve, f_p(X) piecewise linear in level (knots 0, 20, 30, 36, 42 kDN), on 99 other visits at the usual trace position
(WASP-39 and TRAPPIST-1 held out), held constant above the level its training light reached:
    Q_p(X) = X (1 + curve(X) + f_p(min(X, lmax_p)))
If the zig-zag is the brightest pixels' response, it should go away here, with no per-visit factor and no SOSS.

Variants, curve only (no flows), masks as in the pipeline: box / grow with the shared curve; box / grow with f_p for
each prior (0.001, 0.003, 0.01 per 10 kDN); and with the zero group (flag_pipeline_zero.py) for prior 0.003.
Depths and scores as flag_pipeline_zero.py (ratio light curves against the pipeline box; SOSS offset over 2.0-2.8 um;
scatter about a cubic over 0.86-2.06 um in 0.04 and 0.2 um bins; correlation with November's slope factor).
  python prism_multi/flag_pipeline_pixel.py [visit]
Output: runs/prism_multi/pipeline/<visit>/pixel.txt, pixel.npz; box-sum cache pixel_flux.npz (delete it to recompute)
"""
import sys

import numpy as np

import flag_pipeline as FPL
import flag_pipeline_fit as P
import flag_pipeline_levels as LV
import flag_pipeline_plots as FP
import flag_pipeline_zero as ZZ
import flow_law as FL
import spill_flag_test as SF
import transit_test_bestmodel as TB

KN = np.array([0, 20e3, 30e3, 36e3, 42e3])
SIGS = ('0.001', '0.003', '0.01')
FPIX = 'runs/prism_multi/diff/pixel_level_shape_rec.npz'


def fpix(sig):
    """per-pixel coefficients (24, 512, 5) and caps (24, 512) of f_p for one prior"""
    z = np.load(FPIX)
    a = z[f'a|{sig}'].reshape(24, 512, len(KN))
    lmax = z[f'lmax|{sig}'].reshape(24, 512)
    return a, np.where(lmax > 0, lmax, np.inf)


def resp_pix(X, a, cap):
    """X (nb, ng, 24, 512): X (1 + curve(X) + f_p(min(X, cap)))"""
    Xc = np.minimum(X, cap[None, None])
    f = sum(a[..., j][None, None]*np.maximum(Xc - k, 0)/1e4 for j, k in enumerate(KN))
    return SF.resp(SF.TH_M2, X) + X*f


def main(v):
    z = np.load(P.OUT/v/'extract.npz')
    bad, bc, Xmed = z['bad'], z['bc'], z['Xmed']
    assert FL.LEVELS == 'recorded'
    files = SF.block_files(v)
    M, fl, _ = FPL.masks(Xmed)
    use0 = Xmed[0] > ZZ.R0MIN
    A_ = {s: fpix(s) for s in SIGS}
    for s in SIGS:
        a, cap = A_[s]
        fm = sum(a[..., j]*np.maximum(np.minimum(Xmed[1], cap) - k, 0)/1e4 for j, k in enumerate(KN))
        has = np.abs(a).sum(-1) > 0
        print(f'{v}: prior {s}: pixels with f_p {has.sum()}; f_p at the first read of the median ramp, pixels above '
              f'30 kDN: median {np.median(fm[Xmed[1] > 30e3])*100:+.2f} %, rms {np.std(fm[Xmed[1] > 30e3])*100:.2f} %',
              flush=True)
    names = ['box', 'grow'] + [f'{m}, pixel {s}' for s in SIGS for m in ('box', 'grow')] + \
        ['grow + zero, pixel 0.003', 'zero alone, pixel 0.003']
    cache = P.OUT/v/'pixel_flux.npz'
    flux = {k: [] for k in names}
    for i, f in enumerate([] if cache.exists() else files):
        zz = np.load(f)
        R = (zz['blk'] - zz['bgblk'][:, :, None])[:, :, FL.RW]
        X = TB.fix(FL.level_of(R, 1), bad[None, None]).astype(np.float32)
        del R
        dY = np.diff(SF.resp(SF.TH_M2, X), axis=1).astype(np.float32)
        for m in ('box', 'grow'):
            flux[m].append(FPL.rates(dY, M[m]).sum(1))
        for s in SIGS:
            Y = resp_pix(X, *A_[s])
            dY = np.diff(Y, axis=1).astype(np.float32)
            for m in ('box', 'grow'):
                flux[f'{m}, pixel {s}'].append(FPL.rates(dY, M[m]).sum(1))
            if s == '0.003':
                Zg = Y[:, 0].astype(np.float32)
                flux['grow + zero, pixel 0.003'].append(ZZ.rates0(dY, Zg, M['grow'], use0).sum(1))
                flux['zero alone, pixel 0.003'].append((Zg*use0[None]).sum(1))
            del Y, dY
        del X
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
    dep = {k: np.full(len(wl), np.nan) for k in names}
    for j in np.where(good)[0]:
        scale = S['box'][j, 0]/P.ratio_depth(ref_lc[:, j], A)[0]
        for k in names:
            if np.all(np.isfinite(F[k][sel, j])) and np.median(F[k][sel, j]) > 0:
                dep[k][j] = S['box'][j, 0] + P.ratio_depth(F[k][sel, j]/ref_lc[:, j], A)[0]*scale
    aff = good & D['aff']
    e = 0.5*(S['box'][:, 1] + S['box'][:, 2])
    lines = [f'{v}: each pixel\'s own response f_p (pixel_level_shape_rec, trained without WASP-39 and TRAPPIST-1); '
             'curve only, no flows']
    ref = FP.soss_reference() if v.startswith('wasp39') else None
    if ref is not None:
        so = np.interp(wl, ref[0], ref[1])
        u = good & (wl > 2.0) & (wl < 2.8)
        K = np.load('runs/prism_multi/brainstorm/wasp39_kappa.npz')
        kap = np.full(512, np.nan)
        kap[K['wasp39_cols']] = K['wasp39_k']
        kb = np.array([np.nanmean(kap[c]) for c in bc])
        nov = good & (wl >= 0.86) & (wl < 2.06)
        off0 = np.median(S['box'][u, 0] - so[u])
        lines.append('depth - SOSS (offset over 2.0-2.8 um per variant), ppm; scatter about a cubic over 0.86-2.06 um '
                     '(November: 74-82 / 17-29 with zero point + per-column slope factor; 192-194 / 69-71 without factor)')
        lines.append(f'  {"variant":28s} offset touched mean 1.0-1.45 um  0.04 um (exp)  0.2 um (exp)  r(kappa) '
                     f'left after kappa')
        offs = {}
        for k in names:
            uk = u & np.isfinite(dep[k])
            offs[k] = np.median(dep[k][uk] - so[uk]) if uk.sum() >= 5 else off0
            r = dep[k] - so - offs[k]
            cells = []
            for width in (0.04, 0.2):
                bb = ZZ.binned(wl[nov], r[nov], e[nov], np.arange(0.86, 2.0601, width))
                c = np.polyfit(bb[:, 0], bb[:, 1], 3, w=1/bb[:, 2])
                cells.append(f'{np.std(bb[:, 1] - np.polyval(c, bb[:, 0])):5.0f} ({np.sqrt(np.mean(bb[:, 2]**2)):3.0f})')
            m = aff & np.isfinite(kb) & np.isfinite(r)
            x = wl[m]
            ra = r[m] - np.polyval(np.polyfit(x, r[m], 3), x)
            ka = kb[m] - np.polyval(np.polyfit(x, kb[m], 3), x)
            cc = np.corrcoef(ra, ka)[0, 1]
            left = np.std(ra - np.polyfit(ka, ra, 1)[0]*ka)
            hot = aff & (wl > 1.0) & (wl < 1.45)
            lines.append(f'  {k:28s} {offs[k]:+5.0f} {np.nanmean(r[aff]):+8.0f} {np.nanmean(r[hot]):+10.0f}   '
                         f'{cells[0]}  {cells[1]}   {cc:+.2f}   {left:4.0f}')
        lines.append('per touched box, depth - SOSS - offset (ppm):')
        sh = ['box', 'grow', 'box, pixel 0.003', 'grow, pixel 0.003', 'grow + zero, pixel 0.003', 'zero alone, pixel 0.003']
        lines.append('   wl    ' + ' '.join(f'{k[:16]:>16s}' for k in sh) + '   kappa-1 (%)')
        for j in np.where(aff)[0]:
            lines.append(f'  {wl[j]:.3f} ' + ' '.join(f'{dep[k][j] - so[j] - offs[k]:+16.0f}' for k in sh) +
                         f'   {100*(kb[j] - 1):+6.2f}')
    else:
        lines.append('depth(variant) - depth(same mask, shared curve), ppm, touched boxes; untouched boxes: mean, rms')
        for k in names[2:]:
            base = dep['grow' if k.startswith('grow') else 'box']
            d = dep[k] - base
            lines.append(f'  {k:28s} touched ' + ' '.join(f'{d[j]:+5.0f}' for j in np.where(aff)[0]) +
                         f' | mean {np.nanmean(d[aff]):+.0f}; untouched mean {np.nanmean(d[good & ~aff]):+.1f}, '
                         f'rms {np.nanstd(d[good & ~aff]):.1f}')
    txt = '\n'.join(lines)
    print(txt)
    (P.OUT/v/'pixel.txt').write_text(txt + '\n')
    np.savez(P.OUT/v/'pixel.npz', wl=wl, good=good, aff=aff, **{f'dep|{k}': dep[k] for k in names})


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'wasp39')
