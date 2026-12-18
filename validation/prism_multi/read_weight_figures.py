"""Figures for the read-weight calibration (read_weight_calib.py), for the flag-step report.

  measure   one transit read by read: each read's light curve, then each read's dimming against the whole ramp's
            (the slope is 1 + eta; the spread of the slopes is the response error a depth sees)
  eta       every unit of the training visits: spread of the reads' slopes by level, against photon noise, with the
            fitted response error per read and version 3's stand-in (the leftover)
  weights   the read weights of example pixels, version 3 against calibrated, with each read's error budget
  python prism_multi/read_weight_figures.py [figure ...]    (from validation/, PYTHONPATH=prism_multi, PRISM_ARCHIVE=1)
Output: runs/prism_multi/pipeline/calib/fig_*.png and numbers.txt
"""
import json
import sys

import numpy as np

import flag_pipeline as FPL
import flag_pipeline_plots as FP          # noqa: F401  (the report's matplotlib style)
import read_weight_calib as RC
import spill_flag_test as SF
import zero_group_model as ZG

import matplotlib.pyplot as plt  # noqa: E402

OUT = RC.OUT
CZ = '#009E73'                              # zero group (as zero_group_figures.py)
CGD = ['#BFD3E6', '#8EB4D6', '#5B8FBF', '#2F5F8F', '#1B3F66', '#0F2A47']
CV3 = '#8A8A8A'
CCAL = '#D55E00'
LINES = []


def say(s):
    print(s, flush=True)
    LINES.append(s)


def gd_color(k):
    return CGD[min(k - 1, len(CGD) - 1)]


def read_name(k):
    return 'zero group' if k == 0 else f'gd{k}'


def unit_curves(v, j):
    """kept blocks of unit j: time (h), S_k (nb, K+1), x = ln(W/median) (the visit's white light without the unit),
    slopes and photon errors (read_weight_calib.slopes)"""
    q = dict(np.load(OUT/f'{v}.npz'))
    s, vs, chi, rng = RC.slopes(q)
    Sall = q['S'][q['keep']].astype(float)
    t = q['t'][q['keep']]
    av_all = np.isfinite(Sall[0])
    tot_all = np.where(av_all[None], Sall, 0).sum(2)
    S = Sall[:, j]
    av = av_all[j]
    W = tot_all.sum(1) - tot_all[:, j]
    x = np.log(W/np.median(W))
    return dict(th=(t - t[0])*24, S=S, av=av, x=x, s=s[j], e=np.sqrt(vs[j]), info=q['info'][j], lev=q['lev'][j],
                tau=(t - t.mean())/np.ptp(t), W=W)


def fig_measure(cases):
    """cases: list of (visit, unit index, title). Top: each read's light curve with the white light. Bottom: how much
    deeper each read sees the light change than the white light (slope of ln S_k on ln W, minus 1), with its photon
    error; a unit's reads share a common offset (its colour), their differences are the response errors"""
    fig, axs = plt.subplots(2, len(cases), figsize=(6.0*len(cases), 7.4), gridspec_kw=dict(height_ratios=(1.15, 1)))
    axs = np.atleast_2d(axs).reshape(2, len(cases))
    for i, (v, j, title) in enumerate(cases):
        u = unit_curves(v, j)
        ks = np.where(u['av'])[0]
        ax = axs[0, i]
        ax.plot(u['th'], (u['W']/np.median(u['W']) - 1)*100, '-', color='0.55', lw=2.4, zorder=1,
                label='white light (every other unit)')
        for k in ks:
            f = u['S'][:, k]/np.median(u['S'][:, k])
            lo = u['lev'][k - 1]/1e3 if k else 0
            ax.plot(u['th'], (f - 1)*100, 'o', ms=3.2, color=CZ if k == 0 else gd_color(k + 1),
                    label=f'{read_name(k)}  ({lo:.0f}-{u["lev"][k]/1e3:.0f} kDN)')
        ax.set_xlabel('time since the start of the visit (h)')
        ax.set_ylabel('light / median - 1 (%)')
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7.5, loc='lower left', frameon=False)
        ax = axs[1, i]
        xs = np.arange(len(ks))
        d = (u['s'][ks] - 1)*100
        e = u['e'][ks]*100
        w = 1/e**2
        mu = (w*d).sum()/w.sum()
        ax.axhline(mu, color='0.6', lw=1, ls='--', label=f'the unit\'s mean: {mu:+.1f} %')
        for n, k in enumerate(ks):
            ax.errorbar(n, d[n], yerr=e[n], fmt='o', ms=7, capsize=3, lw=1.5, color=CZ if k == 0 else gd_color(k + 1))
            ax.text(n + 0.12, d[n], f'{d[n] - mu:+.1f}', fontsize=8, va='center')
        ax.set_xticks(xs)
        ax.set_xticklabels([f'{read_name(k)}\n{(u["lev"][k - 1]/1e3 if k else 0):.0f}-{u["lev"][k]/1e3:.0f} kDN' for k in ks],
                           fontsize=8)
        ax.set_xlim(-0.6, len(ks) - 0.2)
        ax.set_ylabel('transit seen by the read,\ndeeper than the white light (%)')
        ax.legend(fontsize=7.5, frameon=False, loc='upper left')
        say(f'measure {v} unit {j} ({title}): levels {np.round(u["lev"]/1e3, 1)} kDN; read slope - 1 (%) '
            + ' '.join(f'{read_name(k)} {d[n]:+.2f} +- {e[n]:.2f}' for n, k in enumerate(ks)) + f'; unit mean {mu:+.2f}')
    fig.tight_layout()
    fig.savefig(OUT/'fig_measure.png', dpi=150)
    plt.close(fig)


def ml_sigma(dev, nvar):
    """maximum-likelihood extra spread s of deviations dev with noise variances nvar (dev ~ N(0, nvar + s^2)), and
    its 1-sigma interval from the likelihood (Delta lnL = 0.5)"""
    grid = np.concatenate([[0], np.geomspace(1e-5, 0.5, 400)])
    ll = np.array([-0.5*np.sum(np.log(nvar + g**2) + dev**2/(nvar + g**2)) for g in grid])
    i = int(np.argmax(ll))
    ok = ll >= ll[i] - 0.5
    return grid[i], grid[ok].min(), grid[ok].max()


def deviations(D, tag):
    """each read's deviation from its unit's fitted offset g_u (model mean out) and its noise variance under the fit
    (photon x kappa_visit x kappa_z, plus the zero group's bias-offset term), i.e. everything but the response"""
    q = np.load(OUT/f'{tag}.npz', allow_pickle=True)
    x = q['x']
    M = RC.model(D)
    sl = M['sl']
    mean, var = M['parts'](x)
    m = D['m']
    s = np.where(m, D['s'], 0)
    w = np.where(m, 1/var, 0)
    g = (w*(s - mean)).sum(1)/w.sum(1)
    dev = np.where(m, s - mean - g[:, None], np.nan)
    C = RC.curves(OUT/f'{tag}.npz')
    isz = np.zeros(m.shape, bool)
    isz[:, 0] = True
    reg = D['info'][:, 3].astype(bool)
    sig = np.zeros(m.shape)
    for t in ('Z', 'G'):
        for rg in (False, True):
            k = m & ((isz if t == 'Z' else ~isz) & (reg[:, None] == rg))
            sig[k] = C['sig'][(t, rg)](D['lev'][k])
    nvar = np.where(m, var - sig**2 - 1/w.sum(1)[:, None], np.nan)
    return dev, np.maximum(nvar, 1e-12), C


SETS = (('fit_t1', 'TRAPPIST-1 (17 training visits)', '#CC79A7'), ('fit_others', 'other stars (68 visits)', '#0072B2'))


def fig_eta():
    cal = RC.pool(verbose=False)[0]
    groups = {'fit_t1': {v for v in cal if v.startswith('trappist1')}, 'fit_others': {v for v in cal if not v.startswith('trappist1')}}
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.2), sharey=True)
    edges = {'Z': [0, 3e3, 6e3, 9e3, 12e3, 15e3, 20e3, 25e3, 32e3],
             'G': [0, 5e3, 10e3, 15e3, 20e3, 25e3, 30e3, 35e3, 40e3, 45e3, 50e3, 56e3]}
    lv = {'Z': np.linspace(0, 32e3, 200), 'G': np.linspace(0, 52e3, 200)}
    say('eta: maximum-likelihood response spread of the reads (%), by top level; fitted curve at the bin centre')
    for tag, lab, col in SETS:
        D = RC.gather(groups[tag])
        dev, nvar, C = deviations(D, tag)
        m = D['m']
        isz = np.zeros(m.shape, bool)
        isz[:, 0] = True
        reg = D['info'][:, 3].astype(bool)
        for i, rg in enumerate((False, True)):
            for jj, t in enumerate(('Z', 'G')):
                ax = axs[i, jj]
                sel = m & (isz if t == 'Z' else ~isz) & (reg[:, None] == rg)
                xs, ys, lo_, hi_ = [], [], [], []
                for lo, hi in zip(edges[t][:-1], edges[t][1:]):
                    k = sel & (D['lev'] >= lo) & (D['lev'] < hi) & np.isfinite(dev)
                    if k.sum() < 12:
                        continue
                    sg, a_, b_ = ml_sigma(dev[k], nvar[k])
                    xc = np.median(D['lev'][k])
                    xs.append(xc/1e3)
                    ys.append(max(sg, 1e-4)*100)
                    lo_.append(max(a_, 1e-4)*100)
                    hi_.append(max(b_, 1e-4)*100)
                    say(f'  {lab[:10]:10s} {"region" if rg else "own"} {t} {lo/1e3:4.0f}-{hi/1e3:2.0f} kDN (n {k.sum():6d}): '
                        f'{sg*100:5.2f} [{a_*100:5.2f}, {b_*100:5.2f}] %, fit {C["sig"][(t, rg)](xc)*100:5.2f} %')
                xs, ys, lo_, hi_ = map(np.array, (xs, ys, lo_, hi_))
                det = lo_ > 0.0101                                  # the 1-sigma interval excludes zero
                ax.errorbar(xs[det], ys[det], yerr=[ys[det] - lo_[det], hi_[det] - ys[det]], fmt='o', ms=5, color=col,
                            capsize=2, lw=1.2, label=f'{lab}: measured' if (i, jj) == (0, 0) else None)
                ax.plot(xs[~det], hi_[~det], 'v', ms=6, color=col, mfc='none', mew=1.4,
                        label=f'{lab}: upper limit (1 sigma)' if (i, jj) == (0, 0) else None)
                ax.plot(lv[t]/1e3, np.maximum(C['sig'][(t, rg)](lv[t])*100, 1e-2), '-', color=col, lw=2,
                        label=f'{lab}: fit' if (i, jj) == (0, 0) else None)
    for i, rg in enumerate((False, True)):
        for jj, t in enumerate(('Z', 'G')):
            ax = axs[i, jj]
            ax.plot(lv[t]/1e3, ZG.leftover(lv[t])*100, '--', color=CV3, lw=1.6,
                    label="version 3's stand-in (leftover)" if (i, jj) == (0, 0) else None)
            ax.set_yscale('log')
            ax.set_ylim(0.01, 6)
            ax.set_xlabel(('zero group' if t == 'Z' else 'group difference') + ': top level of the read (kDN)')
            if jj == 0:
                ax.set_ylabel("read's depth error (% of the depth)")
            ax.set_title(f'{"zero group" if t == "Z" else "group differences"}, '
                         f'{"grow 5x3 regions, summed per column" if rg else "pixels with their own weights"}',
                         fontsize=10)
    axs[0, 0].legend(fontsize=7.5, frameon=False, loc='upper left')
    fig.tight_layout()
    fig.savefig(OUT/'fig_eta.png', dpi=150)
    plt.close(fig)


def unit_budget(v, r, c, tag):
    """the calibrated error budget of the unit holding pixel (r, c) of a target visit, and version 3's weights"""
    import flag_pipeline_fit as P
    z = np.load(P.OUT/v/'extract.npz')
    Xmed = z['Xmed'].astype(float)
    M, fl, _ = FPL.masks(Xmed)
    flag, src = M['grow'], fl.any(0)
    a = ZG.zero_ratio(Xmed)
    delta, nshape, _ = RC.target_info(v)
    C = RC.curves(OUT/f'{tag}.npz')
    rr, cc = RC.source_of(Xmed[0], src)
    reg = bool(src[rr[r, c], cc[r, c]])
    if reg:
        pr, pc = np.where((rr == rr[r, c]) & (cc == cc[r, c]))
        k = pc == c
        pr, pc = pr[k], pc[k]
    else:
        pr, pc = np.array([r]), np.array([c])
    Y = SF.resp(SF.TH_M2, Xmed)
    Gm = np.diff(Y, axis=0)
    ch = np.concatenate([Y[:1]/a, Gm])
    n2 = np.concatenate([((ZG.KTC**2 + Y[0].clip(0))/a**2)[None], 2*FPL.RN**2 + Gm.clip(0)])
    b = RC.budget(Xmed[:, rr[r, c], cc[r, c]], ch[:, pr, pc].sum(1), n2[:, pr, pc].sum(1), len(pr),
                  np.concatenate([[True], ~flag[:, pr, pc].any(1)]), reg, delta, nshape, C)
    om3 = np.load(P.OUT/v/'zero_scheme.npz')['om'][:, r, c]
    om4 = np.load(P.OUT/v/'zcal_scheme.npz')['om'][:, r, c]
    return dict(b=b, om3=om3, om4=om4, reg=reg, rows=pr + 4, delta=delta, nshape=nshape, X=Xmed[:, r, c])


def fig_weights():
    ex = [('wasp39', 11, 110, 'fit_others', 'WASP-39, column 110 (brightest; region rows 13-17)'),
          ('wasp39', 11, 80, 'fit_others', 'WASP-39, column 80 (region; first read 18 kDN)'),
          ('trappist1_1331o001', 11, 110, 'fit_t1', 'TRAPPIST-1 e, column 110 (brightest; region)'),
          ('trappist1_1331o001', 11, 150, 'fit_t1', 'TRAPPIST-1 e, column 150, row 15 (own weights)')]
    fig, axs = plt.subplots(len(ex), 2, figsize=(11.5, 2.75*len(ex)), gridspec_kw=dict(width_ratios=(1, 1.25)))
    say('weights: per read, version 3 and version 4 weights; version 4 budget on the transit change (DN per integration)')
    for i, (v, r, c, tag, lab) in enumerate(ex):
        u = unit_budget(v, r, c, tag)
        b = u['b']
        K1 = len(b['w'])
        names = [read_name(k) for k in range(K1)]
        xs = np.arange(K1)
        ax = axs[i, 0]
        ax.bar(xs - 0.2, u['om3'], 0.38, color=CV3, label='version 3 (leftover stand-in)')
        ax.bar(xs + 0.2, u['om4'], 0.38, color=CCAL, label='version 4 (measured on transits)')
        for k in xs:
            if not b['avail'][k]:
                ax.text(k, 0.03, 'flagged', ha='center', fontsize=7, color='0.4', rotation=90)
        ax.set_xticks(xs)
        ax.set_xticklabels([f'{n}\n{(b["X"][k - 1]/1e3 if k else 0):.0f}-{b["X"][k]/1e3:.0f}k' for k, n in enumerate(names)],
                           fontsize=7.5)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel('weight')
        ax.set_title(lab, fontsize=9.5)
        if i == 0:
            ax.legend(fontsize=7.5, frameon=False)
        ax = axs[i, 1]
        av = b['avail']
        ax.bar(xs[av] - 0.27, b['resp'][av], 0.26, color='#56B4E9', label='response: depth x read error x charge')
        ax.bar(xs[av], b['noise'][av], 0.26, color='#C9C9C9', edgecolor='0.45', lw=0.6, label='noise on the transit change')
        ax.bar(xs[av] + 0.27, b['add'][av], 0.26, color=CZ, label="zero group's offset term")
        ax.set_xticks(xs)
        ax.set_xticklabels(names, fontsize=7.5)
        ax.set_yscale('log')
        ax.set_ylim(0.05, max(30, np.nanmax(b['sig'][av])*2))
        ax.set_ylabel('error on the change (DN)')
        if i == 0:
            ax.legend(fontsize=7.5, frameon=False, loc='upper right')
        say(f'  {lab}: depth {u["delta"]*1e6:.0f} ppm, nshape {u["nshape"]:.0f}, rows {u["rows"].tolist()}, levels '
            f'{np.round(u["X"]/1e3, 1)} kDN')
        for k in range(K1):
            say(f'    {names[k]:10s} charge {b["charge"][k]/1e3:6.2f} kDN  resp {b["resp"][k]:6.2f}  noise {b["noise"][k]:5.2f}  '
                f'add {b["add"][k]:5.2f}  {"flagged" if not av[k] else f"v3 {u["om3"][k]:.2f}  v4 {u["om4"][k]:.2f}"}')
    fig.tight_layout()
    fig.savefig(OUT/'fig_weights.png', dpi=150)
    plt.close(fig)


def fig_results():
    """WASP-39 PRISM - SOSS for versions 3 and 4 (emcee), and the depth errors of TRAPPIST-1 e and h relative to version 2"""
    import flag_pipeline_plots as FP_
    fig = plt.figure(figsize=(12, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=(1.25, 1))
    ax = fig.add_subplot(gs[0, :])
    D, S, e, inside = RC.emcee_spectra('wasp39')
    wl, good = D['wlb'], D['good']
    aff = good & D['aff']
    w_, d_, e_ = FP_.soss_reference()
    so, se = np.interp(wl, w_, d_), np.interp(wl, w_, e_)
    u = good & (wl > 2.0) & (wl < 2.8)
    m = good & (wl >= 0.86) & (wl < 2.06)
    say('results: WASP-39 PRISM - SOSS (ppm, offset over 2.0-2.8 um), 0.86-2.06 um')
    for k, (sc, col, lab) in enumerate((('zero', CV3, 'version 3 (leftover weights)'),
                                         ('zcal', CCAL, 'version 4 (weights measured on transits)'))):
        r = S[sc][:, 0] - so - np.nanmedian(S[sc][u, 0] - so[u])
        ax.errorbar(wl[m] + 0.006*(k - 0.5), r[m], yerr=np.hypot(e[sc][m], se[m]), fmt='o', ms=4, lw=0.8, capsize=0,
                    color=col, label=lab)
        say(f'  {lab}: rms {np.nanstd(r[m]):.0f} ppm over {m.sum()} boxes (mean error {np.nanmean(np.hypot(e[sc][m], se[m])):.0f})')
    ax.axhline(0, color='0.3', lw=0.8)
    ax.axvspan(wl[aff].min() - 0.02, wl[aff].max() + 0.02, color='0.85', alpha=0.35, lw=0, zorder=0)
    ax.set_xlim(0.84, 2.08)
    ax.set_xlabel('wavelength (um); shaded: bins with a flagged pixel')
    ax.set_ylabel('PRISM - SOSS (ppm)')
    ax.set_title('WASP-39 b against NIRISS SOSS (emcee depths, 0.04 um bins)', fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc='lower left', ncol=2)
    for i, (v, title) in enumerate((('trappist1_1331o001', 'TRAPPIST-1 e'), ('trappist1_01981o053e04101', 'TRAPPIST-1 h'))):
        ax = fig.add_subplot(gs[1, i])
        D, S, e, inside = RC.emcee_spectra(v)
        wl = D['wlb']
        aff = D['good'] & D['aff']
        mm = inside
        for k, (sc, col, lab) in enumerate((('zero', CV3, 'version 3'), ('zcal', CCAL, 'version 4'))):
            ratio = e[sc]/e['grow']
            ax.plot(wl[mm] + 0.006*(k - 0.5), ratio[mm], 'o', ms=5, color=col, label=lab)
            say(f'  {title} {lab}: depth error / version 2, touched median {np.nanmedian(ratio[aff]):.3f}, inside untouched '
                f'{np.nanmedian(ratio[inside & ~aff]):.3f}')
        ax.axhline(1, color='0.3', lw=0.8)
        ax.axvspan(wl[aff].min() - 0.02, wl[aff].max() + 0.02, color='0.85', alpha=0.35, lw=0, zorder=0)
        ax.set_ylim(0.75, 1.3)
        ax.set_xlabel('wavelength (um); shaded: bins with a flagged pixel')
        ax.set_ylabel('depth error / version 2')
        ax.set_title(f'{title}: depth errors in the bins version 3 and 4 change', fontsize=10)
        ax.legend(fontsize=8, frameon=False, loc='upper right')
    fig.tight_layout()
    fig.savefig(OUT/'fig_results.png', dpi=150)
    plt.close(fig)


def fig_full():
    """the full step: spectra of the current step and version 4 for every bin and their difference (fig_full); each
    bin's residual rms for both, and version 4's depth error and residual rms relative to the current step
    (fig_full_res)"""
    import flag_pipeline_plots as FP_
    vis = (('trappist1_1331o001', 'TRAPPIST-1 e'), ('trappist1_01981o053e04101', 'TRAPPIST-1 h'), ('wasp39', 'WASP-39 b'))
    fig, axs = plt.subplots(len(vis), 2, figsize=(14, 3.7*len(vis)), gridspec_kw=dict(width_ratios=(1.35, 1)))
    fr, axr = plt.subplots(len(vis), 2, figsize=(14, 3.4*len(vis)), gridspec_kw=dict(width_ratios=(1.2, 1)))
    cbox = FP_.COL['box']
    for i, (v, title) in enumerate(vis):
        D, S, e, res = RC.full_compare(v)
        wl, good, aff = D['wlb'], D['good'], D['good'] & D['aff']
        m = good & np.isfinite(S['zcal'][:, 0])
        shade = (wl[aff].min() - 0.02, wl[aff].max() + 0.02)
        last = i == len(vis) - 1
        # spectra
        ax = axs[i, 0]
        off = 0
        if v.startswith('wasp39'):
            w_, d_, e_ = FP_.soss_reference()
            u = good & (wl > 2.0) & (wl < 2.8)
            ax.plot(w_, d_, '-', color='0.35', lw=1, label='NIRISS SOSS (PRISM profile)', zorder=1)
        for k, (sc, col, lab) in enumerate((('box', cbox, 'current step (box flags)'),
                                             ('zcal', CCAL, 'version 4 over every column'))):
            if v.startswith('wasp39'):
                off = np.nanmedian(S[sc][u, 0] - np.interp(wl[u], w_, d_))
            ax.errorbar(wl[m] + 0.004*(k - 0.5), S[sc][m, 0] - off, yerr=e[sc][m], fmt='o', ms=2.4, lw=0.6,
                        color=col, label=lab)
        ax.axvspan(*shade, color='0.85', alpha=0.35, lw=0, zorder=0)
        if not v.startswith('wasp39'):
            lo_, hi_ = np.nanpercentile(S['box'][m, 0], [2, 98])
            ax.set_ylim(lo_ - 0.25*(hi_ - lo_), hi_ + 0.25*(hi_ - lo_))
        ax.set_ylabel('depth (ppm)' + (', offset to SOSS' if v.startswith('wasp39') else ''))
        ax.set_title(f'{title}: every bin, emcee depths', fontsize=10)
        ax.legend(fontsize=7.5, frameon=False, loc='upper left' if v.startswith('wasp39') else 'lower left')
        if last:
            ax.set_xlabel('wavelength (um); shaded: bins with a flagged pixel')
        # the difference, from the ratio of the two light curves (shared noise cancels; decompose_report)
        ax = axs[i, 1]
        q = np.load(OUT/f'decomp_res_{v}.npz')
        dd = q['V4_over_box']
        ax.errorbar(wl[m], dd[m, 0], yerr=dd[m, 1], fmt='o', ms=2.8, lw=0.6, color=CCAL, capsize=0,
                    label='each bin')
        un = m & ~D['aff']
        first = True
        for lo, hi in zip(np.arange(0.5, 5.5, 0.5), np.arange(1.0, 6.0, 0.5)):
            s_ = un & (wl >= lo) & (wl < hi) & np.isfinite(dd[:, 0])
            if s_.sum() >= 3:
                w = 1/dd[s_, 1]**2
                mu = (dd[s_, 0]*w).sum()/w.sum()
                ax.errorbar(0.5*(lo + hi), mu, yerr=max(1/np.sqrt(w.sum()), np.std(dd[s_, 0])/np.sqrt(s_.sum())),
                            xerr=0.25, fmt='s', ms=5, color='0.15', lw=1.2, capsize=0, zorder=5,
                            label='weighted mean per 0.5 um, unflagged bins' if first else None)
                first = False
        ax.axhline(0, color='0.3', lw=0.8)
        ax.axvspan(*shade, color='0.85', alpha=0.35, lw=0, zorder=0)
        lim = np.nanpercentile(np.abs(dd[m, 0]), 97)*1.3
        ax.set_ylim(-lim, lim)
        ax.set_ylabel('version 4 - current (ppm)')
        ax.set_title(f'{title}: the difference, from ratio light curves', fontsize=10)
        ax.legend(fontsize=7, frameon=False, loc='lower left')
        if last:
            ax.set_xlabel('wavelength (um)')
        # residuals per wavelength
        ax = axr[i, 0]
        for sc, col, lab, mk in (('box', cbox, 'current step', 'o'), ('zcal', CCAL, 'version 4', '.')):
            ax.plot(wl[m], res[sc][m], mk, ms=3.2 if mk == 'o' else 5, color=col, label=lab,
                    mfc='none' if mk == 'o' else col)
        ax.set_yscale('log')
        ax.axvspan(*shade, color='0.85', alpha=0.35, lw=0, zorder=0)
        ax.set_ylabel('residual rms per block (ppm)')
        ax.set_title(f'{title}: light-curve residuals per bin (emcee fits)', fontsize=10)
        ax.legend(fontsize=7.5, frameon=False, loc='upper center')
        if last:
            ax.set_xlabel('wavelength (um)')
        ax = axr[i, 1]
        r_e = e['zcal']/e['box']
        r_r = res['zcal']/res['box']
        ax.plot(wl[m], r_e[m], 'o', ms=3.5, color=CCAL, label='depth error, version 4 / current')
        ax.plot(wl[m], r_r[m], '.', ms=4, color='0.35', label='residual rms, version 4 / current')
        ax.axhline(1, color='0.3', lw=0.8)
        ax.axvspan(*shade, color='0.85', alpha=0.35, lw=0, zorder=0)
        ax.set_ylim(0.6, 1.25)
        ax.set_ylabel('ratio to the current step')
        ax.set_title(f'{title}: version 4 against the current step', fontsize=10)
        ax.legend(fontsize=7.5, frameon=False, loc='lower right')
        if last:
            ax.set_xlabel('wavelength (um)')
        say(f'full {title}: median depth-error ratio v4/current: touched {np.nanmedian(r_e[aff]):.3f}, untouched '
            f'{np.nanmedian(r_e[good & ~D["aff"]]):.3f}; residual rms ratio touched {np.nanmedian(r_r[aff]):.3f}, '
            f'untouched {np.nanmedian(r_r[good & ~D["aff"]]):.3f}')
    for f_, name in ((fig, 'fig_full'), (fr, 'fig_full_res')):
        f_.tight_layout()
        f_.savefig(OUT/f'{name}.png', dpi=150)
        plt.close(f_)


def fig_guard():
    """the zero-group guard on the median ramps: each pixel's zero group light Z/a against its first group difference
    G1 (both after the pixel's own response), with the guard's band and the pixels it catches"""
    import flag_pipeline_fit as P
    vis = (('trappist1_1331o001', 'TRAPPIST-1 e'), ('trappist1_01981o053e04101', 'TRAPPIST-1 h'), ('wasp39', 'WASP-39 b'))
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.1), sharey=True)
    fpa, fcap = RC.PX.fpix('0.003')
    for ax, (v, title) in zip(axs, vis):
        z = np.load(P.OUT/v/'extract.npz')
        Xmed = z['Xmed'].astype(float)
        a = float(np.load(P.OUT/v/'zcal_scheme.npz')['a'])
        Y = RC.PX.resp_pix(Xmed[None], fpa, fcap)[0]
        Zl, G1 = Y[0]/a, Y[1] - Y[0]
        g = RC.zero_guard(Xmed, a)
        lit = G1 > 300
        ax.plot(G1[lit & ~g]/1e3, (Zl/G1)[lit & ~g], '.', ms=1.5, color='0.55', alpha=0.4, rasterized=True,
                label=f'lit pixels ({(lit & ~g).sum()})')
        xx = np.geomspace(0.3, 60, 200)
        for s in (1, -1):
            ax.plot(xx, 1 + s*(RC.GUARD + 0.1/xx), '--', color='0.25', lw=0.9, label='guard limits' if s == 1 else None)
        gl = g & lit
        ax.plot(G1[gl]/1e3, (Zl/G1)[gl], 'o', ms=5, mfc='none', mec=CCAL, mew=1.3,
                label=f'guarded, lit ({gl.sum()}); all guarded: {g.sum()}')
        for r, c in zip(*np.where(gl)):
            if G1[r, c] > 1e3:
                ax.annotate(f'row {r + 4}, col {c}', (G1[r, c]/1e3, Zl[r, c]/G1[r, c]), xytext=(6, 4),
                            textcoords='offset points', fontsize=7.5, color=CCAL)
        ax.set_xscale('log')
        ax.set_xlim(0.3, 40)
        ax.set_ylim(0, 3.2)
        ax.axhline(1, color='0.3', lw=0.6)
        ax.set_xlabel('first group difference G1 (kDN, median ramp)')
        ax.set_title(f'{title}: zero group a = {a:.4f}', fontsize=10)
        ax.legend(fontsize=7, frameon=False, loc='upper left')
        say(f'guard {title}: {g.sum()} guarded, {gl.sum()} of them with G1 > 300 DN; lit pixels Z/(a G1) 99.9 % range '
            f'{np.percentile((Zl/G1)[lit & (G1 > 2e3) & ~g], 0.05):.2f}-{np.percentile((Zl/G1)[lit & (G1 > 2e3) & ~g], 99.95):.2f}')
    axs[0].set_ylabel('zero group light / first group difference')
    fig.tight_layout()
    fig.savefig(OUT/'fig_guard.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    figs = sys.argv[1:] or ['measure', 'eta', 'weights']
    if 'guard' in figs:
        fig_guard()
    if 'measure' in figs:
        fig_measure([('toi1899_04227o011e04101', 47, 'TOI-1899 (a 3.5 % transit): column 108, grow 5x3 region'),
                     ('trappist1_09256o007e04101', 22, 'TRAPPIST-1, a training visit: column 109, region')])
    if 'eta' in figs:
        fig_eta()
    if 'weights' in figs:
        fig_weights()
    if 'results' in figs:
        fig_results()
    if 'full' in figs:
        fig_full()
    (OUT/'numbers.txt').write_text('\n'.join(LINES) + '\n')
