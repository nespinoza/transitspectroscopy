"""full spectra: version 4 plain row sum (zcal) vs optimal extraction (zopt: row-covariance weights), and the hybrid
(plain sum in flagged bins, optimal elsewhere); WASP-39 against SOSS, G395H and Carter & May PRISM"""
import sys; sys.path.insert(0, 'prism_multi'); sys.path.insert(0, 'prism_multi/doc/model_overview/scripts')
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import flag_pipeline_plots as FP
from wasp39_prism_minus_soss_g395h import REF, cm, onto   # noqa (module also redraws its own figure)
P = 'runs/prism_multi/pipeline'
vis = [('wasp39', 'WASP-39 b'), ('trappist1_1331o001', 'TRAPPIST-1 e'), ('trappist1_01981o053e04101', 'TRAPPIST-1 h')]
fig = plt.figure(figsize=(12.5, 15)); go = fig.add_gridspec(3, 1, hspace=0.22)
for i, (v, t) in enumerate(vis):
    gs = go[i].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.05); ax, ae = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    z = np.load(f'{P}/calib/full_{v}.npz'); fits = FP.fits_table(v)
    ds = z['depth|zcal']; do = np.full_like(ds, np.nan)
    for j in range(len(do)):
        if f'zopt|{j}' in fits: do[j] = fits[f'zopt|{j}']['depth']
    m = z['good'] & np.isfinite(ds[:, 0]) & np.isfinite(do[:, 0]); w = z['wl'][m]; fl = z['aff'][m]
    es, eo = [0.5*(x[m, 1] + x[m, 2]) for x in (ds, do)]
    ds, do = ds[m, 0], do[m, 0]
    dh, eh = np.where(fl, ds, do), np.where(fl, es, eo)                # hybrid
    off = 0
    if v == 'wasp39':
        ws, dss, _ = FP.soss_reference(); u = (w > 2.0) & (w < 2.8); off = np.median(dh[u] - np.interp(w[u], ws, dss))
        for rn, c in (('SOSS', 'C3'), ('G395H', 'C2')):
            r = REF[rn]; ax.fill_between(r['wave'], (r['dep'] - r['err'])/1e4, (r['dep'] + r['err'])/1e4, color=c, alpha=0.35, lw=0,
                                        label=f'{"NIRISS SOSS" if rn == "SOSS" else "NIRSpec G395H"} (Carter & May R100)')
        ax.plot(cm['wave'], cm['dep']/1e4, 's', ms=3, mfc='none', mew=0.6, color='0.55', label='Carter & May PRISM', zorder=2)
    ax.errorbar(w - 0.004, (ds - off)/1e4, es/1e4, fmt='o', ms=2.6, lw=0.5, color='0.6', mfc='none', mew=0.6,
                label='version 4, plain sum over 24 rows', zorder=3)
    ax.errorbar(w + 0.004, (dh - off)/1e4, eh/1e4, fmt='o', ms=3, lw=0.7, color='C0',
                label='optimal weights (plain sum kept in flagged bins, ringed)', zorder=4)
    ax.plot(w[fl] + 0.004, (dh[fl] - off)/1e4, 'o', ms=6, mfc='none', mec='k', mew=0.5, zorder=5)
    lo, hi = np.percentile(dh - off, [1, 99]); pad = 0.25*(hi - lo)
    if v == 'wasp39': lo, hi = 2.03e4, (dh - off + eh)[w < 4.6].max(); pad = 0.12*(hi - lo)
    ax.set_ylim((lo - pad)/1e4, (hi + pad)/1e4)
    ax.set_ylabel('depth (%)' + (', offset to SOSS' if v == 'wasp39' else ''))
    ax.set_title(f'{t}: NIRSpec PRISM, version 4, emcee depths' + (f' (shifted {-off:+.0f} ppm)' if off else ''), fontsize=11)
    ax.legend(fontsize=7.5, frameon=False, loc='upper left', ncol=2)
    ae.plot(w, eo/es, 'o', ms=2.5, color='C0'); ae.plot(w[fl], eo[fl]/es[fl], 'o', ms=5.5, mfc='none', mec='k', mew=0.5)
    ae.axhline(1, color='k', lw=0.6); ae.set_ylim(0.25, 1.45); ae.set_ylabel('error ratio\noptimal / sum', fontsize=8.5)
    for a in (ax, ae): a.set_xlim(0.55, 5.3)
    ax.tick_params(labelbottom=False); ae.set_xlabel('wavelength (um)', fontsize=9)
    for lo_, hi_ in [(0.6, 1.0), (1, 2), (2, 3), (3, 4), (4, 4.5), (4.5, 5), (5, 5.5)]:
        q = ~fl & (w >= lo_) & (w < hi_)
        if q.sum() > 2: ae.text(0.5*(lo_ + min(hi_, 5.3)), 1.3, f'{np.median(eo[q]/es[q]):.2f}', ha='center', fontsize=8, color='C0', bbox=dict(fc='white', ec='none', pad=0.5))
    print(t, 'offset', round(off), '| flagged', fl.sum(), '| median err sum/opt >4.5um', np.median(es[w > 4.5]).round(), np.median(eh[w > 4.5]).round())
plt.savefig(f'{P}/calib/full_spectra_opt.png', dpi=140, bbox_inches='tight')
plt.savefig('prism_multi/doc/model_overview/full_spectra_opt.png', dpi=140, bbox_inches='tight')
