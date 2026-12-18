"""full transmission spectra, version 4 after the hot-pixel + IPC fixes, vs the state before (pre_hot)"""
import sys; sys.path.insert(0, 'prism_multi')
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import flag_pipeline_plots as FP
P = 'runs/prism_multi/pipeline'
vis = [('wasp39', 'WASP-39 b'), ('trappist1_1331o001', 'TRAPPIST-1 e'), ('trappist1_01981o053e04101', 'TRAPPIST-1 h')]
fig, axs = plt.subplots(3, 1, figsize=(12, 11))
for ax, (v, t) in zip(axs, vis):
    def get(d):
        z = np.load(f'{P}/{d}calib/full_{v}.npz'); dep = z['depth|zcal']
        m = z['good'] & np.isfinite(dep[:, 0])
        return z['wl'][m], dep[m, 0], 0.5*(dep[m, 1] + dep[m, 2])
    w0, d0, e0 = get('pre_hot/'); w, d, e = get('')
    off = 0
    if v == 'wasp39':
        ws, ds, es = FP.soss_reference()
        u = (w > 2.0) & (w < 2.8); off = np.median(d[u] - np.interp(w[u], ws, ds))
        ax.plot(ws, ds/1e4, '-', color='C3', lw=1.2, label='NIRISS SOSS (PRISM profile)', zorder=4)
    ax.plot(w0, (d0 - off)/1e4, 'o', ms=3.5, mfc='none', color='0.6', mew=0.7, label=f'before ({len(w0)} bins; hot columns skipped/dropped)', zorder=2)
    ax.errorbar(w, (d - off)/1e4, e/1e4, fmt='o', ms=2.8, lw=0.6, color='C0', label=f'now ({len(w)} bins; hot pixels + IPC fixed)', zorder=3)
    lo, hi = np.percentile(d - off, [1, 99]); pad = 0.2*(hi - lo)
    if v == 'wasp39':
        lo, hi = 2.03e4, (d - off + e)[w < 4.6].max(); pad = 0.12*(hi - lo)
    ax.set_ylim((lo - pad)/1e4, (hi + pad)/1e4); ax.set_xlim(0.55, 5.25)
    ax.set_ylabel('transit depth (%)' + (', offset to SOSS' if v == 'wasp39' else ''))
    ax.set_title(f'{t}: NIRSpec PRISM, version 4, emcee depths', fontsize=11)
    ax.legend(fontsize=8, frameon=False, loc='upper left', ncol=1 if v == 'wasp39' else 2)
    if v == 'wasp39':
        for x, s in [(1.4, 'H$_2$O'), (1.85, 'H$_2$O'), (2.75, 'H$_2$O'), (4.05, 'SO$_2$'), (4.35, 'CO$_2$')]:
            k = np.abs(w - x) < 0.08
            ax.annotate(s, (x, (d - off + e)[k].max()/1e4 + 0.006), ha='center', fontsize=9, color='0.3')
        print('offset to SOSS (ppm):', round(off))
axs[-1].set_xlabel('wavelength (um)')
plt.tight_layout(); plt.savefig(f'{P}/calib/full_spectra_now.png', dpi=140); plt.savefig('prism_multi/doc/model_overview/full_spectra_now.png', dpi=140)
