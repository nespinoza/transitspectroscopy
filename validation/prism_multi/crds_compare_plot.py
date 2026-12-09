"""Figures for crds_compare.py (reads runs/prism_multi/diff/crds_compare.npz).
  python prism_multi/crds_compare_plot.py   (from validation/, PYTHONPATH=prism_multi)
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                       # noqa: E402
import numpy as np                                                    # noqa: E402

import crds_compare as CC                                             # noqa: E402
import flow_law as FL                                                 # noqa: E402
import joint_depletion as JD                                          # noqa: E402
import joint_shared_law as SL                                         # noqa: E402
import plot_gdiff_newmodels as PG                                     # noqa: E402

Z = np.load(CC.OUT/'crds_compare.npz')
KEYS = [m[0] for m in CC.MODELS]
STY = {k: (lab, c, ls) for k, lab, c, ls in CC.MODELS}
LEV = np.arange(0, 40001, 2500)


def th_of(split):
    return {k: Z[f'{split}_{k}'] for k in KEYS}, Z[f'dp_{split}']


def models(P, split):
    th, dp = th_of(split)
    X = P['X']
    ok, _ = FL.validity(X, JD.REACH)
    ok &= P['sel'][None]
    dX, cols = CC.raw_columns(P)
    out = {}
    for k in KEYS:
        out[k] = CC.predict(dX, cols, ok, th[k], Z['gcoef'], dp if k == 'pix' else None)
    return dX, ok, out, dp.reshape(24, 512)


def fig_chi():
    vis, chi = list(Z['vis']), Z['chi']
    o = np.argsort(chi[:, KEYS.index('pix')])[::-1]
    fig, ax = plt.subplots(figsize=(8, 7.5))
    for j, k in enumerate(KEYS):
        lab, c, _ = STY[k]
        ax.plot(chi[o, j], np.arange(len(vis)), 'o', color=c, ms=7, label=lab, mec='white', mew=0.8)
    ax.set_yticks(np.arange(len(vis)))
    ax.set_yticklabels([vis[i] + (' *' if vis[i].startswith(JD.HELD) else '') for i in o], fontsize=8)
    ax.set_xscale('log')
    ax.set_xlabel('chi2/n of the predicted group differences (lower is better; << 1 because ramps are medians)')
    ax.grid(axis='x', color='0.9', lw=0.6)
    ax.set_title('Every visit predicted from a fit on the other half of the targets (A <-> B)\n'
                 'CRDS curves are not fitted; * = the usual held-out targets', fontsize=10)
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.09), ncol=2)
    fig.savefig(CC.DOC/'crds_compare_chi.png', dpi=110, bbox_inches='tight')
    plt.close(fig)


def binned(dX, ok, pred, F, Xm, fmin=1000):
    m = ok & (F[None] > fmin)
    r = ((pred - dX)/np.maximum(F[None], 1))[m]
    lv = Xm[m]
    idx = np.digitize(lv, LEV)
    med = np.array([np.median(r[idx == i]) if (idx == i).sum() > 30 else np.nan for i in range(1, len(LEV))])
    return med


def fig_level(vf):
    A = set(Z['A'])
    panels = {'all 23 visits (each predicted from the other half)': [], 'WASP-39 (held-out fit)': [],
              'TRAPPIST-1, 5 visits (held-out fit)': []}
    acc = {p: {k: [] for k in KEYS} for p in panels}
    for v in Z['vis']:
        P = JD.prepare(v, vf)
        Xm = 0.5*(P['X'][1:] + P['X'][:-1])
        for p, split in ((list(panels)[0], 'B' if v in A else 'A'),
                         (list(panels)[1], 'held-out' if v == 'wasp39' else None),
                         (list(panels)[2], 'held-out' if v.startswith('trappist1') else None)):
            if split is None:
                continue
            dX, ok, mod, _ = models(dict(P), split)
            for k in KEYS:
                pred, F = mod[k]
                m = ok & (F[None] > 1000)
                acc[p][k].append((((pred - dX)/np.maximum(F[None], 1))[m], Xm[m]))
        print(v, flush=True)
    fig, axs = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    lc = 0.5*(LEV[1:] + LEV[:-1])/1e3
    for ax, p in zip(axs, panels):
        for k in KEYS:
            r = np.concatenate([a for a, _ in acc[p][k]])
            lv = np.concatenate([b for _, b in acc[p][k]])
            idx = np.digitize(lv, LEV)
            med = [np.median(r[idx == i])*100 if (idx == i).sum() > 30 else np.nan for i in range(1, len(LEV))]
            lab, c, ls = STY[k]
            ax.plot(lc, med, color=c, ls=ls, marker='o', ms=4, lw=1.8, label=lab)
        ax.axhline(0, color='k', lw=0.6)
        ax.set_title(p, fontsize=10)
        ax.set_xlabel('level during the group difference (kDN)')
        ax.grid(color='0.92', lw=0.6)
    axs[0].set_ylabel('median (model - data) / pixel rate  (%)')
    axs[0].set_ylim(-2.5, 2.5)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=9)
    fig.suptitle('Fractional misfit of the group differences against level (valid group differences, pixels '
                 'brighter than 1000 DN/group)\nrate profiled per pixel, so only the shape against level counts; '
                 'curves off scale are clipped', fontsize=10, y=1.03)
    fig.savefig(CC.DOC/'crds_compare_level.png', dpi=110, bbox_inches='tight')
    plt.close(fig)


def fig_curve():
    X = np.linspace(500, 40000, 80)
    th, dp = th_of('all')
    reg = (slice(4, 20), slice(40, 470))

    def crds_band(c):
        Q = np.stack([sum(c[m][reg]*x**m for m in range(2, len(c)))/x for x in X])
        Q = Q.reshape(len(X), -1)
        return np.percentile(Q, [2.5, 16, 50, 84, 97.5], axis=1)*100
    b22, b24 = crds_band(CC.CO22), crds_band(CC.CO24)
    ours = SL.curve(th['ours'][SL.C_CUR], X)*100
    pixc = SL.curve(th['pix'][SL.C_CUR], X)*100
    f = SL.curve(Z['gcoef'], X)*100
    d = dp[np.abs(dp) > 0.1]
    pb = pixc[:, None] + f[:, None]*np.percentile(d, [2.5, 16, 84, 97.5])[None]
    a = Z['all_crds22af'][CC.C22]
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, rel in zip(axs, (False, True)):
        base = b22[2] if rel else 0
        for b, c, lab in ((b22, '#8c8c8c', 'CRDS 0022'), (b24, '#c7a76c', 'CRDS 0024')):
            ax.fill_between(X/1e3, b[0] - base, b[4] - base, color=c, alpha=0.15, lw=0)
            ax.fill_between(X/1e3, b[1] - base, b[3] - base, color=c, alpha=0.3, lw=0)
            ax.plot(X/1e3, b[2] - base, color=c, ls='--', lw=2, label=f'{lab}: pixel median, 68/95% of pixels')
        ax.plot(X/1e3, a*b22[2] - base, color='#1f4e9c', lw=2, label=f'{a:.2f} x CRDS 0022 median (fitted with our flow)')
        ax.plot(X/1e3, ours - base, color='#e07b39', lw=2, label='ours: star curve + flow')
        ax.fill_between(X/1e3, pb[:, 0] - base, pb[:, 3] - base, color='#b8202f', alpha=0.12, lw=0)
        ax.fill_between(X/1e3, pb[:, 1] - base, pb[:, 2] - base, color='#b8202f', alpha=0.25, lw=0)
        ax.plot(X/1e3, pixc - base, color='#b8202f', lw=2,
                label=f'ours + per-pixel u: common curve, 68/95% of the {len(d)} pixels with |d_p| > 0.1')
        ax.axhline(0, color='k', lw=0.6)
        ax.set_xlabel('level X (kDN)')
        ax.grid(color='0.92', lw=0.6)
    axs[0].set_ylabel('response departure Q/X - 1  (%)')
    axs[0].set_title('Charge lost to non-linearity at each level (Q = linear signal)', fontsize=10)
    axs[1].set_ylabel('difference from the CRDS 0022 pixel median  (%)')
    axs[1].set_title('Same, relative to the CRDS 0022 median', fontsize=10)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=9)
    fig.savefig(CC.DOC/'crds_compare_curve.png', dpi=110, bbox_inches='tight')
    plt.close(fig)


def fig_gdiff(v, vf):
    P = JD.prepare(v, vf)
    _, nint = FL.levels(v, vf)
    split = 'held-out' if v.startswith(JD.HELD) else ('B' if v in set(Z['A']) else 'A')
    dX, ok, mod, d = models(dict(P), split)
    col = PG.pick_columns(P['X'], ok, P['F'])[0][0]
    pk = PG.pick_columns(P['X'], ok, P['F'])[1][col]
    k = np.arange(1, dX.shape[0] + 1)
    fig, axs = plt.subplots(2, 5, figsize=(19, 7), sharex=True, gridspec_kw=dict(height_ratios=[2, 1.2], hspace=0.12,
                                                                                  wspace=0.3))
    for j, dr in enumerate((-2, -1, 0, 1, 2)):
        r = pk + dr
        ax, axr = axs[0, j], axs[1, j]
        o = ok[:, r, col]
        y = dX[:, r, col]
        sig = np.sqrt((max(y[o].mean(), 0) + 2*JD.RN**2)/nint)*1.2533
        ax.errorbar(k[o], y[o], sig, fmt='o', color='k', ms=4, zorder=3, label='data')
        big = 2*sig
        for key in KEYS:
            lab, c, ls = STY[key]
            mm = mod[key][0][:, r, col]
            ax.plot(k[o], mm[o], color=c, ls=ls, lw=1.6, label=lab)
            axr.plot(k[o], mm[o] - y[o], color=c, ls=ls, marker='o', ms=3, lw=1.2)
            if key not in ('crds22', 'crds24'):
                big = max(big, np.abs(mm - y)[o].max())
        axr.fill_between(k[o], -sig, sig, color='0.88', zorder=0)
        axr.axhline(0, color='k', lw=0.6)
        axr.set_ylim(-1.3*big, 1.3*big)
        lo, hi = y[o].min(), y[o].max()
        pad = 0.15*(hi - lo) + 1
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(f'row {r + 4} ({dr:+d} from peak), d_p = {d[r, col]:+.2f}\n'
                     f'last valid level {P["X"][1:, r, col][o][-1]/1e3:.1f} kDN', fontsize=9)
        axr.set_xlabel('group difference k')
    axs[0, 0].set_ylabel('group difference (DN/group)')
    axs[1, 0].set_ylabel('model - data (DN)')
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=4, fontsize=9)
    fig.suptitle(f'{v}, column {col}: group differences against CRDS and our models (fit without this target: '
                 f'{split}); grey = 1 sigma; CRDS-only residuals may run off scale', fontsize=10, y=0.99)
    fig.savefig(CC.DOC/f'crds_compare_gdiff_{v}.png', dpi=100, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    vf = FL.visit_files()
    fig_chi()
    fig_curve()
    for v in ('wasp39', 'trappist1_1331o001', 'kepler51'):
        fig_gdiff(v, vf)
    fig_level(vf)
