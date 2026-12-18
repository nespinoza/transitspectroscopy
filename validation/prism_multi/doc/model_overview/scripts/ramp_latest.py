"""Ramps of the brightest column, TRAPPIST-1 e and WASP-39 b, with the model the pipeline applies:
shared M2 curve on recorded levels + each pixel's f_p + M2 flows. Data and model in kDN against group; model - data."""
import sys; sys.path.insert(0, 'prism_multi')
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import flag_pipeline_pixel as PX, spill_law2 as S2, spill_flag_test as SF, flag_pipeline_fit as P
a, cap = PX.fpix('0.003')
def model_levels(X, Qf, redist, ok):
    """light F and start q0 fitted by least squares on the valid reads: Q_k = q0 + F k + (charge moved in up to k)"""
    Q = Qf(X); K = X.shape[0]
    C = np.concatenate([np.zeros((1,) + Q.shape[1:]), np.cumsum(redist, 0)])
    v = np.concatenate([np.ones((1,) + Q.shape[1:], bool), np.cumprod(ok, 0).astype(bool)])
    k = np.arange(K)[:, None, None]*np.ones_like(Q)
    y = Q - C; w = v.astype(float); n = w.sum(0)
    km, ym = (w*k).sum(0)/n, (w*y).sum(0)/n
    F = (w*(k - km)*(y - ym)).sum(0)/np.maximum((w*(k - km)**2).sum(0), 1e-9)
    q0 = ym - F*km
    return q0 + F*k + C, F
def invert(Qm, Qfun_pix, x0):
    xs = np.linspace(-2e3, 70e3, 7201); qs = Qfun_pix(xs); return np.interp(Qm, qs, xs)
vis = [('trappist1_1331o001', 'TRAPPIST-1 e (1331 obs. 1)'), ('wasp39', 'WASP-39 b')]
fig, axs = plt.subplots(2, 4, figsize=(15, 7.6), gridspec_kw=dict(height_ratios=[2.2, 1.3]))
for vi, (v, title) in enumerate(vis):
    z = np.load(P.OUT/v/'extract.npz'); X = z['Xmed'].astype(float)
    ok = S2.valid_groups(X)
    pk = X[-1].argmax(0); cc = np.arange(512)
    allv = np.array([ok[:, max(pk[j]-2, 0):pk[j]+3, j].all() for j in cc]) & (cc > 16) & (cc < 500) & ~np.isin(cc, [124, 125, 126, 129, 130, 131, 256, 257, 258])
    c = int(cc[allv][np.argmax(X[-1].max(0)[allv])]); r0 = int(pk[c])
    rows = range(r0 - 2, r0 + 3)
    red = S2.redistribution(X, ok)
    full = lambda Y: PX.resp_pix(Y[None], a, cap)[0]
    shared = lambda Y: SF.resp(SF.TH_M2, Y)
    Qm_f, F_f = model_levels(X, full, red, ok)
    Qm_s, F_s = model_levels(X, shared, np.zeros_like(red), ok)
    ng = X.shape[0]; g = np.arange(ng)
    ax, axr = axs[0, 2*vi], axs[1, 2*vi]
    ax2, axr2 = axs[0, 2*vi + 1], axs[1, 2*vi + 1]
    cols = plt.cm.viridis(np.linspace(0.05, 0.85, 5))
    for i, r in enumerate(rows):
        xd = X[:, r, c]
        fp = lambda xs, r=r: (SF.resp(SF.TH_M2, xs) + xs*sum(a[r, c, j]*np.maximum(np.minimum(xs, cap[r, c]) - k, 0)/1e4 for j, k in enumerate(PX.KN)))
        xm = invert(Qm_f[:, r, c], fp, xd[0])
        xs_ = invert(Qm_s[:, r, c], lambda xs: SF.resp(SF.TH_M2, xs), xd[0])
        valid = np.r_[True, np.cumprod(ok[:, r, c]).astype(bool)]
        lab = f'row {r} ' + ('(peak)' if r == r0 else f'({r - r0:+d})')
        for axx in (ax, ax2) if i == 2 else (ax,):
            pass
        tgt = ax if i == 2 else ax2
        tgt.plot(g[valid], xd[valid]/1e3, 'o', color=cols[i], ms=6, label=lab + ' data')
        tgt.plot(g[~valid], xd[~valid]/1e3, 'o', color=cols[i], ms=6, mfc='none')
        tgt.plot(g, xm/1e3, '-', color=cols[i], lw=1.6)
        tgt.plot(g, xs_/1e3, ':', color=cols[i], lw=1.2)
        tr = axr if i == 2 else axr2
        tr.plot(g[valid], (xm - xd)[valid], 'o-', color=cols[i], ms=4, lw=1.3, label=lab)
        tr.plot(g[valid], (xs_ - xd)[valid], 's:', color=cols[i], ms=3, lw=1.0, mfc='none')
        print(v, 'col', c, 'row', r, 'X last', round(xd[-1]), 'model-data full', np.round((xm - xd)[valid]).astype(int), 'shared only', np.round((xs_ - xd)[valid]).astype(int))
    ax.set_title(f'{title}: column {c}, peak row {r0}', fontsize=10); ax2.set_title(f'{title}: rows $\\pm1$, $\\pm2$', fontsize=10)
    for t in (ax, ax2):
        t.set_ylabel('level (kDN)'); t.legend(fontsize=7.5, frameon=False, loc='upper left'); t.set_xticks(g)
    for t in (axr, axr2):
        t.axhline(0, color='k', lw=0.6); t.set_ylabel('model - data (DN)'); t.set_xlabel('group (0 = zero read)'); t.set_xticks(g)
    lim = max(np.abs(axr.get_ylim()).max(), np.abs(axr2.get_ylim()).max()); 
fig.legend(handles=[plt.Line2D([], [], color='k', lw=1.6, label='model: shared curve + pixel f$_p$ + flows (as applied)'),
                    plt.Line2D([], [], color='k', lw=1.2, ls=':', label='shared curve only (no flows, no f$_p$)'),
                    plt.Line2D([], [], color='k', marker='o', mfc='none', ls='', label='group outside the fit range (not used)')],
           loc='lower center', ncol=3, fontsize=8.5, frameon=False)
plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig('prism_multi/doc/model_overview/fig_ramp_latest.png', dpi=150)
