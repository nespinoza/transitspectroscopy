"""Spectra on recorded levels (current products) against the same pipeline on rebuilt levels (the snapshot in
runs/prism_multi/pipeline_rebuilt/<visit>/spectra_rebuilt.npz, made before the 2026-12-13 rerun).

Rebuilt levels, R - R0 + (R1 - R0), put bright pixels 2-5.5 kDN below what they recorded, so the response curve was
read too low (flow_law.LEVELS). WASP-39 b is compared with NIRISS SOSS (offset matched over 2.0-2.8 um, separately for
each spectrum); TRAPPIST-1 has no truth, so the change per bin is shown.
  python prism_multi/flag_pipeline_compare.py <visit>
Output: runs/prism_multi/pipeline/<visit>/compare_levels.txt, compare_levels.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import flag_pipeline_fit as P  # noqa: E402
import flag_pipeline_plots as FP  # noqa: E402

OLD = Path('runs/prism_multi/pipeline_rebuilt')
COL = {'box': '#0072B2', 'grow': '#D55E00'}
LAB = {'box': 'current step (box flags)', 'grow': 'new step (grow 5x3)'}


def binned(wl, r, e, edges):
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (wl >= a) & (wl < b) & np.isfinite(r) & np.isfinite(e) & (e > 0)
        if m.sum():
            w = 1/e[m]**2
            out.append(((a + b)/2, (r[m]*w).sum()/w.sum(), np.sqrt(1/w.sum())))
    return np.array(out)


def main(v):
    D = P.load(v)
    S = FP.spectra(v, D, FP.fits_table(v))
    O = np.load(OLD/v/'spectra_rebuilt.npz')
    wl, good = D['wlb'], D['good'] & O['good']
    aff = good & (D['aff'] | O['aff'])
    assert np.allclose(np.nan_to_num(O['wlb']), np.nan_to_num(wl))
    new = {s: S[s] for s in ('box', 'grow')}
    old = {s: O[s] for s in ('box', 'grow')}
    err = {k: 0.5*(x[:, 1] + x[:, 2]) for k, x in (('new', new['box']), ('old', old['box']))}
    name = P.target(v)['name']
    lines = [f'{name} ({v}): spectra on recorded levels (now) vs rebuilt levels (before), ppm']
    ref = FP.soss_reference() if v.startswith('wasp39') else None
    if ref is not None:
        so = np.interp(wl, ref[0], ref[1])
        u = good & (wl > 2.0) & (wl < 2.8)
        m = good & (wl < 2.8)
        hot = aff & (wl > 1.0) & (wl < 1.45)
        edges = np.arange(0.6, 2.81, 0.2)
        lines.append('depth - SOSS, offset matched over 2.0-2.8 um per spectrum:')
        lines.append(f'  {"spectrum":38s} offset  touched mean  1.0-1.45 um  rms per bin  0.2-um rms  chi2(0.2 um)')
        R = {}
        for lev, X in (('rebuilt', old), ('recorded', new)):
            for s in ('box', 'grow'):
                d = X[s][:, 0]
                e = 0.5*(X[s][:, 1] + X[s][:, 2])
                off = np.median(d[u] - so[u])
                r = d - so - off
                R[(lev, s)] = r
                b = binned(wl[m], r[m], e[m], edges)
                lines.append(f'  {lev + " levels, " + LAB[s]:38s} {off:+6.0f}  {np.nanmean(r[aff]):+8.0f}  '
                             f'{np.nanmean(r[hot]):+10.0f}  {np.nanstd(r[m]):9.0f}  {np.sqrt(np.mean(b[:, 1]**2)):9.0f}'
                             f'  {np.sum((b[:, 1]/b[:, 2])**2):6.0f}/{len(b)}')
        lines.append('November-style (cloude_brainstorming.md E1): 0.86-2.06 um, weighted bin means, scatter about a cubic in '
                     'wavelength (November, column sums: 74-82 ppm in 0.04 um bins, 17-29 ppm in 0.2 um bins):')
        nov = good & (wl >= 0.86) & (wl < 2.06)
        for lev, X in (('rebuilt', old), ('recorded', new)):
            for s in ('box', 'grow'):
                e = 0.5*(X[s][:, 1] + X[s][:, 2])
                cells = []
                for width in (0.04, 0.2):
                    bb = binned(wl[nov], R[(lev, s)][nov], e[nov], np.arange(0.86, 2.0601, width))
                    c = np.polyfit(bb[:, 0], bb[:, 1], 3, w=1/bb[:, 2])
                    res = bb[:, 1] - np.polyval(c, bb[:, 0])
                    cells.append(f'{width:.2f} um: {np.std(res):4.0f} ppm (expected {np.sqrt(np.mean(bb[:, 2]**2)):3.0f}, '
                                 f'{len(bb)} bins)')
                lines.append(f'  {lev + " levels, " + LAB[s]:38s} ' + '; '.join(cells))
        lines.append('per touched bin, depth - SOSS - offset:')
        lines.append('   wl     rebuilt box  rebuilt new  recorded box  recorded new   error')
        for j in np.where(aff)[0]:
            lines.append(f'  {wl[j]:.3f} {R[("rebuilt", "box")][j]:+11.0f} {R[("rebuilt", "grow")][j]:+12.0f} '
                         f'{R[("recorded", "box")][j]:+13.0f} {R[("recorded", "grow")][j]:+13.0f} {err["new"][j]:7.0f}')
        fig, axs = plt.subplots(2, 1, figsize=(10.5, 7.4), sharex=True, sharey=True)
        for ax, lev in zip(axs, ('rebuilt', 'recorded')):
            X = old if lev == 'rebuilt' else new
            for s, dx in (('box', -0.004), ('grow', 0.004)):
                e = 0.5*(X[s][:, 1] + X[s][:, 2])
                ax.errorbar(wl[m] + dx, R[(lev, s)][m], yerr=e[m], fmt='o', ms=3, lw=0.6, color=COL[s], label=LAB[s])
            ax.axhline(0, color='0.3', lw=0.8)
            for j in np.where(aff)[0]:
                ax.axvspan(wl[j] - 0.015, wl[j] + 0.015, color='0.9', lw=0, zorder=0)
            ax.set_ylabel('PRISM - SOSS (ppm)')
            ax.set_title(f'{lev} levels' + (' (before)' if lev == 'rebuilt' else ' (now)'), fontsize=9, loc='left')
            ax.legend(fontsize=7, loc='lower right')
        axs[1].set_xlabel('wavelength (um)')
        axs[1].set_xlim(0.6, 2.85)
        fig.suptitle(f'{name}: PRISM minus NIRISS SOSS, offset matched over 2.0-2.8 um. Grey: bins with flagged pixels',
                     fontsize=10)
    else:
        lines.append('depth(recorded) - depth(rebuilt) per bin:')
        lines.append('   wl     box     new step   error   touched')
        dif = {s: new[s][:, 0] - old[s][:, 0] for s in ('box', 'grow')}
        for j in np.where(aff)[0]:
            lines.append(f'  {wl[j]:.3f} {dif["box"][j]:+6.0f} {dif["grow"][j]:+8.0f} {err["new"][j]:7.0f}   yes')
        unt = good & ~aff
        for s in ('box', 'grow'):
            lines.append(f'  {LAB[s]}: touched bins mean {np.nanmean(dif[s][aff]):+.0f}, median {np.nanmedian(dif[s][aff]):+.0f}'
                         f'; untouched bins mean {np.nanmean(dif[s][unt]):+.1f}, rms {np.nanstd(dif[s][unt]):.1f}')
        cells = []
        for lev, dd in (('recorded', np.load(P.OUT/v/'diff.npy')), ('rebuilt', O['diff'])):
            w = 1/(dd[:, 3]*dd[:, 4])**2                                     # error x beta, as flag_pipeline_fit.diff
            cells.append(f'{lev} {(dd[:, 2]*w).sum()/w.sum():+.0f} +- {1/np.sqrt(w.sum()):.0f}')
        lines.append('  new - current step (ratio light curves): ' + '; '.join(cells))
        lo = max(np.nanmin(wl[aff]) - 0.25, np.nanmin(wl[good]))
        hi = min(np.nanmax(wl[aff]) + 0.25, 2.5)
        z = good & (wl > lo) & (wl < hi)
        fig, axs = plt.subplots(2, 1, figsize=(10.5, 7.0), sharex=True, gridspec_kw=dict(height_ratios=(2.2, 1)))
        for s, dx in (('box', -0.003), ('grow', 0.003)):
            axs[0].errorbar(wl[z] + dx, new[s][z, 0], yerr=[new[s][z, 1], new[s][z, 2]], fmt='o', ms=3, lw=0.6,
                            color=COL[s], label=LAB[s] + ', recorded levels')
            axs[0].plot(wl[z] + dx, old[s][z, 0], 'o', ms=4, mfc='none', mew=0.9, color=COL[s], alpha=0.7,
                        label=LAB[s] + ', rebuilt levels')
            axs[1].plot(wl[z] + dx, dif[s][z], 'o', ms=3.5, color=COL[s], label=LAB[s])
        axs[1].axhline(0, color='0.3', lw=0.8)
        for ax in axs:
            for j in np.where(aff)[0]:
                ax.axvspan(wl[j] - 0.015, wl[j] + 0.015, color='0.9', lw=0, zorder=0)
        axs[0].set_ylabel('depth (ppm)')
        axs[1].set_ylabel('recorded - rebuilt (ppm)')
        axs[1].set_xlabel('wavelength (um)')
        axs[0].legend(fontsize=7, ncol=2)
        axs[0].set_title(f'{name}: spectra with recorded levels (filled) and rebuilt levels (open). Grey: bins with '
                         'flagged pixels', fontsize=9)
    txt = '\n'.join(lines)
    print(txt)
    (P.OUT/v/'compare_levels.txt').write_text(txt + '\n')
    fig.tight_layout()
    fig.savefig(P.OUT/v/'compare_levels.png', dpi=130)


if __name__ == '__main__':
    main(sys.argv[1])
