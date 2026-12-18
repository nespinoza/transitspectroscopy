"""Figures of flag_pipeline.py / flag_pipeline_fit.py: what the two flag steps keep, the white light, the two transit
spectra and their difference, and the light-curve residuals per wavelength.

  python prism_multi/flag_pipeline_plots.py <visit>
Figures in runs/prism_multi/pipeline/<visit>/: masks.png, white.png, spectra.png, residuals.png, touched_lcs.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import flag_pipeline_fit as P  # noqa: E402

OUT = Path('runs/prism_multi/pipeline')
COL = {'box': '#0072B2', 'grow': '#D55E00'}          # Okabe-Ito blue / vermillion, colour-blind safe
LAB = {'box': 'current step: box flags', 'grow': 'new step: per-pixel flags + grow 5x3'}
SIZES = [1, 2, 4, 8, 16, 32, 64]
plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.25, 'axes.spines.top': False,
                     'axes.spines.right': False})


def fin(a):
    return a[np.isfinite(a)]


def fits_table(v):
    z = np.load(OUT/v/'spec_fits.npz', allow_pickle=True)
    return dict(z['fits'].item())


def spectra(v, D, fits):
    """depth (ppm) and errors per box and scheme; untouched boxes share the 'box' fit"""
    nb = len(D['wlb'])
    S = {}
    for s in P.SCHEMES:
        d = np.full((nb, 3), np.nan)
        for j in range(nb):
            k = f'{s}|{j}' if (s == 'box' or D['aff'][j]) else f'box|{j}'
            if k in fits:
                d[j] = fits[k]['depth']
        S[s] = d
    return S


def fig_masks(v, D):
    z = np.load(OUT/v/'extract.npz')
    fl, mb, mg, Xmed = z['fl'], z['mask_box'], z['mask_grow'], z['Xmed']
    K = fl.shape[0]
    src = fl.any(0)
    cols = np.where(src.any(0))[0]
    c0, c1 = max(cols.min() - 8, 0), min(cols.max() + 9, 512)
    rr = np.where(src.any(1))[0]
    r0, r1 = max(rr.min() - 6, 0), min(rr.max() + 7, 24)
    fig, axs = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True)
    cmap = plt.get_cmap('viridis', K + 1)
    for ax, (s, m) in zip(axs, (('box', mb), ('grow', mg))):
        keep = (~m).sum(0)[r0:r1, c0:c1]
        im = ax.imshow(keep, origin='lower', aspect='auto', cmap=cmap, vmin=-0.5, vmax=K + 0.5,
                       extent=(c0 - 0.5, c1 - 0.5, r0 + 4 - 0.5, r1 + 4 - 0.5))
        yy, xx = np.where(src[r0:r1, c0:c1])
        ax.plot(xx + c0, yy + r0 + 4, 'x', color='w', ms=4, mew=1)
        for b in D['bc']:
            if c0 <= b[0] < c1:
                ax.axvline(b[0] - 0.5, color='w', lw=0.4, alpha=0.5)
        tc = np.unique(D['bc'][D['aff'] & D['good']].ravel())
        light = np.diff(Xmed, axis=0)[:, :, tc]
        kept = ((~m)[:, :, tc]*light).sum()/light.sum()
        ax.set_title(f'{LAB[s]}: group differences kept per pixel (x: flagged at 50 kDN); '
                     f'{kept*100:.1f}% of the touched bins\' light kept', fontsize=9)
        ax.set_ylabel('row')
        ax.grid(False)
    axs[1].set_xlabel('column (thin lines: 3-column boxes = spectral bins)')
    cb = fig.colorbar(im, ax=axs, ticks=range(K + 1), fraction=0.02)
    cb.set_label('group differences kept')
    fig.suptitle(f'{v}: what each flag step keeps (median ramp)', fontsize=10)
    fig.savefig(OUT/v/'masks.png', dpi=130, bbox_inches='tight')
    plt.close(fig)


def fig_white(v, D):
    W = np.load(OUT/v/'white_mcmc.npz')
    p = json.loads(str(W['par']))
    t, y, mod = W['t'], W['y'], W['model']
    cfg = P.config(v)
    T = P.target(v)
    sel = W['sel']
    M = P.Model(t, D['th'][sel], D['texp'], T['per'], cfg['kind'], {k: D['reg'][k][sel] for k in cfg.get('reg', [])})
    sysm = M.sys(p)
    tr = M.transit(p)
    th = (t - p['t0'])*24
    res = (y - mod)*1e6
    fig, axs = plt.subplots(2, 2, figsize=(11, 6), gridspec_kw=dict(width_ratios=(3, 1)))
    ax = axs[0, 0]
    ax.plot(th, y, '.', ms=2.5, color='0.55', label='data (blocks of 20 integrations)')
    ax.plot(th, mod, '-', color='k', lw=1, label='transit x systematics')
    ax.plot(th, sysm*tr.max(), '--', color='0.3', lw=0.8, label='systematics')
    ax.set_ylabel('relative flux')
    ax.legend(fontsize=7, loc='lower left')
    ax.set_title(f'{T["name"]} white light ({v}): transit x {cfg["kind"]} trend'
                 f'{" + trace y" if cfg.get("reg") else ""}{" + GP" if np.any(W["gp"] != 0) else ""}, first '
                 f'{int(W["trim"])} blocks dropped, {len(D["t"]) - int(W["trim"]) - len(t)} clipped; untouched bins only',
                 fontsize=9)
    ax = axs[1, 0]
    ax.plot(th, res, '.', ms=2.5, color='0.55')
    gpc = W['gp']*1e6 if 'gp' in W.files else np.zeros_like(res)
    if np.any(gpc != 0):
        ax.plot(th, gpc, '-', color=COL['grow'], lw=1.2, label='GP (Matern-3/2) correlated component')
    n = 10
    nb = len(res)//n
    ax.plot(th[:nb*n].reshape(nb, n).mean(1), res[:nb*n].reshape(nb, n).mean(1), 'o', ms=3.5, color='k',
            label=f'binned x{n}')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xlabel('hours from mid-transit')
    ax.set_ylabel('residual (ppm)')
    ax.legend(fontsize=7)
    ax = axs[0, 1]
    rms = P.binned_rms(res, SIZES)
    ax.loglog(SIZES, rms, 'o-', color='k', ms=3, label='residuals')
    ax.loglog(SIZES, rms[0]/np.sqrt(SIZES), '--', color='0.5', label='white noise')
    if np.any(gpc != 0):
        r2 = P.binned_rms(res - gpc, SIZES)
        ax.loglog(SIZES, r2, 'o-', color=COL['grow'], ms=3, label='residuals - GP')
        ax.loglog(SIZES, r2[0]/np.sqrt(SIZES), ':', color=COL['grow'])
    ax.set_xlabel('blocks per bin')
    ax.set_ylabel('rms (ppm)')
    ax.legend(fontsize=7)
    ax = axs[1, 1]
    names = [str(n_) for n_ in W['names']]
    ch = W['chain']
    i, k = names.index('rp'), names.index('q1')
    ax.plot(ch[::10, i]**2*1e6, ch[::10, k], ',', color='0.3', alpha=0.4)
    ax.set_xlabel('depth (ppm)')
    ax.set_ylabel('q1')
    ax.set_title('posterior samples', fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT/v/'white.png', dpi=130)
    plt.close(fig)


def soss_reference():
    """WASP-39 b SOSS spectrum through the PRISM line profile in 0.04 um bins, same orbit (wasp39_juliet.py)"""
    f = Path('runs/wasp39/juliet/spectra.npz')
    if not f.exists():
        return None
    s = np.load(f, allow_pickle=True)['soss']
    m = s[:, 0] < 2.8
    return s[m, 0], s[m, 1], 0.5*(s[m, 2] + s[m, 3])


def fig_spectra(v, D, fits):
    S = spectra(v, D, fits)
    dif = np.load(OUT/v/'diff.npy')
    wl = D['wlb']
    aff = D['aff'] & D['good']
    T = P.target(v)
    fig, axs = plt.subplots(3, 1, figsize=(11, 9), sharex=True, gridspec_kw=dict(height_ratios=(3, 1.6, 1.1)))
    ax = axs[0]
    for s, off in (('box', -0.004), ('grow', 0.004)):
        d = S[s]
        ax.errorbar(wl + off, d[:, 0], yerr=[d[:, 1], d[:, 2]], fmt='o', ms=2.5, lw=0.7, color=COL[s], label=LAB[s],
                    alpha=0.9)
    if v == 'wasp39':
        ref = soss_reference()
        if ref is not None:
            # SOSS has its own depth offset: matched to the current PRISM spectrum over 2.0-2.8 um (no flags there)
            m = (wl > 2.0) & (wl < 2.8) & np.isfinite(S['box'][:, 0])
            off = np.median(S['box'][m, 0]) - np.median(ref[1][(ref[0] > 2.0) & (ref[0] < 2.8)])
            ax.errorbar(ref[0], ref[1] + off, yerr=ref[2], fmt='s', ms=3, color='0.25', mfc='none', lw=0.7,
                        label=f'NIRISS SOSS (same orbit, PRISM line profile), {off:+.0f} ppm')
    lo, hi = np.nanpercentile(np.r_[S['box'][:, 0], S['grow'][:, 0]], [1, 99])
    ax.set_ylim(lo - 0.25*(hi - lo), hi + 0.25*(hi - lo))
    for j in np.where(aff)[0]:
        ax.axvspan(wl[j] - 0.015, wl[j] + 0.015, color='0.85', lw=0, zorder=0)
    ax.set_ylabel('transit depth (ppm)')
    ax.legend(fontsize=7, loc='upper right')
    ax.set_title(f'{T["name"]} ({v}): transmission spectra, 3-column bins; grey: bins the flag step touches', fontsize=9)
    ax = axs[1]
    ax.axhline(0, color='k', lw=0.6)
    ax.errorbar(dif[:, 1], dif[:, 2], yerr=dif[:, 3]*dif[:, 4], fmt='o', ms=3.5, color='k',
                label='from the ratio of the two light curves (shared noise cancels)')
    dd = S['grow'][aff, 0] - S['box'][aff, 0]
    ax.plot(wl[aff], dd, '_', ms=9, color=COL['grow'], label='difference of the two independent fits')
    ax.set_ylabel('new - current (ppm)')
    ax.legend(fontsize=7)
    ax = axs[2]
    e_b = 0.5*(S['box'][:, 1] + S['box'][:, 2])
    e_g = 0.5*(S['grow'][:, 1] + S['grow'][:, 2])
    ax.plot(wl[aff], e_g[aff]/e_b[aff], 'o', ms=3.5, color=COL['grow'])
    ax.axhline(1, color='k', lw=0.6)
    ax.set_ylabel('error new / current')
    ax.set_xlabel('wavelength (um)')
    lo_w = wl[aff].min() if aff.any() else 0.6
    hi_w = wl[aff].max() if aff.any() else 2.0
    for a in axs:
        a.set_xlim(0.55, np.nanmax(wl) + 0.05)
    fig.tight_layout()
    fig.savefig(OUT/v/'spectra.png', dpi=130)
    # zoom on the touched bins
    for a in axs:
        a.set_xlim(lo_w - 0.15, hi_w + 0.15)
    m = (wl > lo_w - 0.15) & (wl < hi_w + 0.15)
    vals = np.r_[S['box'][m, 0], S['grow'][m, 0]]
    lo, hi = np.nanpercentile(vals, [2, 98])
    axs[0].set_ylim(lo - 0.3*(hi - lo), hi + 0.3*(hi - lo))
    fig.savefig(OUT/v/'spectra_zoom.png', dpi=130)
    plt.close(fig)
    return S, dif


def fig_residuals(v, D, fits):
    W = np.load(OUT/v/'white_mcmc.npz')
    sel = W['sel']
    t = D['t'][sel]
    wl = D['wlb']
    good = np.where(D['good'])[0]
    R = {s: np.full((len(t), len(wl)), np.nan) for s in P.SCHEMES}
    for s in P.SCHEMES:
        for j in good:
            k = f'{s}|{j}' if (s == 'box' or D['aff'][j]) else f'box|{j}'
            if k in fits:
                R[s][:, j] = fits[k]['res']
    p = json.loads(str(W['par']))
    th = (t - p['t0'])*24
    order = np.argsort(wl[good])
    jj = good[order]
    nbin = 5
    nb = len(t)//nbin
    fig = plt.figure(figsize=(12, 10.5))
    gs = fig.add_gridspec(4, 3, height_ratios=(1, 1, 0.8, 0.8), width_ratios=(1, 1, 0.03))

    def zmap(Rs, cols):
        """5-block means of each bin's residuals in units of that bin's 5-block noise (white noise: unit scatter)"""
        r = Rs[:nb*nbin][:, cols]
        r = r/np.nanstd(r, 0)[None]
        return np.nanmean(r.reshape(nb, nbin, -1), 1).T*np.sqrt(nbin)

    for i, s in enumerate(P.SCHEMES):
        ax = fig.add_subplot(gs[0, i])
        im = ax.imshow(zmap(R[s], jj), aspect='auto', origin='lower', cmap='RdBu_r', vmin=-3, vmax=3,
                       extent=(th[0], th[nb*nbin - 1], 0, len(jj)), interpolation='nearest')
        yt = np.linspace(0, len(jj) - 1, 8).astype(int)
        ax.set_yticks(yt + 0.5)
        ax.set_yticklabels([f'{wl[jj[k]]:.2f}' for k in yt])
        ax.set_ylabel('wavelength (um)')
        ax.set_title(f'{LAB[s]}: residuals ({nbin}-block bins)', fontsize=9)
        ax.grid(False)
        ta = np.where(D['aff'][jj])[0]
        if len(ta):
            for k in ta:
                ax.plot([th[0]], [k + 0.5], '>', color='k', ms=4, clip_on=False)
    cax = fig.add_subplot(gs[0, 2])
    fig.colorbar(im, cax=cax).set_label('residual / noise of the bin')
    ax = fig.add_subplot(gs[1, 0])
    ta = np.where(D['aff'][jj])[0]
    if len(ta):
        sub = jj[ta]
        dd = R['grow'][:nb*nbin, sub] - R['box'][:nb*nbin, sub]
        img = np.nanmean((dd/np.nanstd(dd, 0)[None]).reshape(nb, nbin, -1), 1).T*np.sqrt(nbin)
        ax.imshow(img, aspect='auto', origin='lower', cmap='RdBu_r', vmin=-3, vmax=3,
                  extent=(th[0], th[nb*nbin - 1], 0, len(sub)), interpolation='nearest')
        yt = np.linspace(0, len(sub) - 1, min(len(sub), 8)).astype(int)
        ax.set_yticks(yt + 0.5)
        ax.set_yticklabels([f'{wl[sub[k]]:.2f}' for k in yt])
    ax.set_title('new - current residuals, touched bins (same units)', fontsize=9)
    ax.set_xlabel('hours from mid-transit')
    ax.grid(False)
    ax = fig.add_subplot(gs[1, 1])
    for s in P.SCHEMES:
        js = good if s == 'box' else np.where(D['aff'] & D['good'])[0]
        rr = np.nanmean([P.binned_rms(fin(R[s][:, j]), SIZES)/np.nanstd(R[s][:, j]) for j in js], 0)
        ax.loglog(SIZES, rr, 'o-', ms=3, color=COL[s],
                  label=f'{LAB[s]} ({"all" if s == "box" else "touched"} bins)')
    if (D['aff'] & D['good']).any():
        js = np.where(D['aff'] & D['good'])[0]
        rr = np.nanmean([P.binned_rms(fin(R['box'][:, j]), SIZES)/np.nanstd(R['box'][:, j]) for j in js], 0)
        ax.loglog(SIZES, rr, 's--', ms=3, color=COL['box'], mfc='none', label='current step, touched bins')
    ax.loglog(SIZES, 1/np.sqrt(SIZES), ':', color='0.4', label='white noise')
    ax.set_xlabel('blocks per bin')
    ax.set_ylabel('rms / unbinned rms (mean over bins)')
    ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[2, :2])
    for s in P.SCHEMES:
        js = good if s == 'box' else np.where(D['aff'] & D['good'])[0]
        rms = np.array([np.nanstd(R[s][:, j]) for j in js])
        ex = np.array([D['E'][s][j]/np.median(D['F'][s][sel, j]) for j in js])
        ax.plot(wl[js], rms/ex, 'o', ms=2.8, color=COL[s], label=LAB[s])
    ax.axhline(1, color='k', lw=0.6)
    ax.set_ylabel('residual rms / photon+read noise')
    ax.legend(fontsize=7)
    ax.set_xlim(0.55, np.nanmax(wl) + 0.05)
    ax = fig.add_subplot(gs[3, :2], sharex=ax)
    for s in P.SCHEMES:
        js = good if s == 'box' else np.where(D['aff'] & D['good'])[0]
        b = np.array([P.beta(fin(R[s][:, j]), [4, 8, 16, 32]) for j in js])
        ax.plot(wl[js], b, 'o', ms=2.8, color=COL[s], label=LAB[s])
    ax.axhline(1, color='k', lw=0.6)
    ax.set_ylabel('beta (red noise, 4-32 blocks)')
    ax.set_xlabel('wavelength (um)')
    fig.suptitle(f'{P.target(v)["name"]} ({v}): light-curve residuals per wavelength', fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT/v/'residuals.png', dpi=130)
    plt.close(fig)
    return R


def fig_touched(v, D, fits):
    W = np.load(OUT/v/'white_mcmc.npz')
    p = json.loads(str(W['par']))
    th = (D['t'][W['sel']] - p['t0'])*24
    js = np.where(D['aff'] & D['good'])[0]
    if not len(js):
        return
    sel = js[np.linspace(0, len(js) - 1, min(6, len(js))).astype(int)]
    fig, axs = plt.subplots(2, len(sel), figsize=(2.3*len(sel), 5), sharex=True, squeeze=False)
    n = 5
    nb = len(th)//n
    for i, j in enumerate(sel):
        for s, off in (('box', 0.0), ('grow', -0.004)):
            r = fits[f'{s}|{j}']
            y = r['y'] + off
            axs[0, i].plot(th[:nb*n].reshape(nb, n).mean(1), np.nanmean(y[:nb*n].reshape(nb, n), 1), '.', ms=3,
                           color=COL[s])
            axs[0, i].plot(th, r['model'] + off, '-', color='k', lw=0.7)
            rr = r['res']*1e6
            axs[1, i].plot(th[:nb*n].reshape(nb, n).mean(1), np.nanmean(rr[:nb*n].reshape(nb, n), 1) + (0 if s == 'box' else -1500),
                           '.', ms=3, color=COL[s])
        axs[0, i].set_title(f'{D["wlb"][j]:.3f} um', fontsize=8)
        axs[1, i].set_xlabel('h from mid-transit')
    axs[0, 0].set_ylabel('relative flux (new step offset)')
    axs[1, 0].set_ylabel('residual ppm (new step -1500)')
    fig.suptitle(f'{v}: light curves of bins the flag step touches (5-block bins); blue current, red new', fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT/v/'touched_lcs.png', dpi=130)
    plt.close(fig)


def soss_compare(v, D, S):
    """WASP-39 b: both PRISM spectra averaged in the SOSS 0.04 um bins, SOSS offset matched over 2.0-2.8 um (bins the
    flag step does not touch), then PRISM - SOSS in the bins that hold touched boxes"""
    ref = soss_reference()
    if ref is None:
        return []
    wl = D['wlb']
    out, lines = {}, []
    for s in P.SCHEMES:
        d, e = S[s][:, 0], 0.5*(S[s][:, 1] + S[s][:, 2])
        rows = []
        for c, ds, es in zip(*ref):
            m = (wl >= c - 0.02) & (wl < c + 0.02) & np.isfinite(d)
            if not m.any():
                continue
            w = 1/e[m]**2
            rows.append((c, (d[m]*w).sum()/w.sum(), 1/np.sqrt(w.sum()), ds, es, bool(D['aff'][m].any())))
        out[s] = np.array(rows)
    for s, a in out.items():
        u = (a[:, 0] > 2.0) & (a[:, 0] < 2.8)
        off = np.median(a[u, 1] - a[u, 3])
        t = a[:, 5] > 0
        r = a[t, 1] - a[t, 3] - off
        e = np.hypot(a[t, 2], a[t, 4])
        lines.append(f'  {LAB[s]:40s}: PRISM - SOSS in the {t.sum()} bins with touched boxes (offset {off:+.0f} ppm from '
                     f'2.0-2.8 um): mean {r.mean():+.0f} ppm, weighted {(r/e**2).sum()/(1/e**2).sum():+.0f} +- '
                     f'{1/np.sqrt((1/e**2).sum()):.0f}, chi2 {((r/e)**2).sum():.1f}/{t.sum()}; untouched 2.0-2.8 um bins '
                     f'chi2 {(((a[u, 1] - a[u, 3] - off)/np.hypot(a[u, 2], a[u, 4]))**2).sum():.1f}/{u.sum()}')
        np.save(OUT/v/f'soss_compare_{s}.npy', a)
    return lines


def summary(v, D, S, dif, R):
    W = np.load(OUT/v/'white_mcmc.npz')
    cfg = P.config(v)
    aff = D['aff'] & D['good']
    lines = [(OUT/v/'white_mcmc.txt').read_text().strip(), '',
             f'systematics: transit x {cfg["kind"]} trend' + (' x (1 + k common mode)' if cfg.get('common_mode') else '')
             + f'; noise per bin: {cfg.get("noise_spec", "white")}; first {cfg["trim"]} blocks dropped', '',
             (OUT/v/'screen.txt').read_text().strip(), '', (OUT/v/'diff.txt').read_text().strip(), '']
    e_b = 0.5*(S['box'][:, 1] + S['box'][:, 2])
    e_g = 0.5*(S['grow'][:, 1] + S['grow'][:, 2])
    lines.append(f'depth error new / current in the touched bins: median {np.median(e_g[aff]/e_b[aff]):.3f} '
                 f'(range {np.min(e_g[aff]/e_b[aff]):.2f}-{np.max(e_g[aff]/e_b[aff]):.2f})')
    sel = W['sel']
    for s in P.SCHEMES:
        js = np.where(aff)[0]
        rms = np.array([np.nanstd(R[s][:, j]) for j in js])
        ex = np.array([D['E'][s][j]/np.median(D['F'][s][sel, j]) for j in js])
        b = np.array([P.beta(fin(R[s][:, j]), [4, 8, 16, 32]) for j in js])
        lines.append(f'  touched bins, {LAB[s]:40s}: residual rms median {np.median(rms)*1e6:.0f} ppm, '
                     f'rms / photon+read {np.median(rms/ex):.2f}, beta median {np.median(b):.2f}')
    g = np.where(D['good'])[0]
    b_all = np.array([P.beta(fin(R['box'][:, j]), [4, 8, 16, 32]) for j in g])
    lines.append(f'  all bins (current step): beta median {np.median(b_all):.2f}, '
                 f'{(b_all > 1.3).sum()} of {len(g)} bins above 1.3')
    fits = fits_table(v)
    tau = np.array([f['tau'] for f in fits.values()])
    acc = np.array([f['acc'] for f in fits.values()])
    lines.append(f'emcee per bin: autocorrelation time median {np.median(tau):.0f} steps (max {tau.max():.0f}), '
                 f'production {P.config(v).get("nprod", 5000)} steps; acceptance {acc.min():.2f}-{acc.max():.2f}')
    if v == 'wasp39':
        lines += ['', 'WASP-39 b against NIRISS SOSS (0.04 um bins, same orbit):'] + soss_compare(v, D, S)
    txt = '\n'.join(lines)
    print(txt)
    (OUT/v/'summary.txt').write_text(txt + '\n')


def main(v):
    D = P.load(v)
    fits = fits_table(v)
    fig_masks(v, D)
    fig_white(v, D)
    S, dif = fig_spectra(v, D, fits)
    R = fig_residuals(v, D, fits)
    fig_touched(v, D, fits)
    summary(v, D, S, dif, R)


if __name__ == '__main__':
    main(sys.argv[1])
