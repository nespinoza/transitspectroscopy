"""PRISM minus SOSS and minus G395H (Carter & May R100), for C&M's PRISM and ours (version 4, latest)"""
import numpy as np, csv, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
T = 'runs/prism_multi/external/carter_may/4_TRANSMISSION_SPECTRA/Fixed_LimbDarkening/'
def rd(f):
    r = list(csv.DictReader(open(T + f)))
    d = {k: np.array([float(x[k]) if x[k] else np.nan for x in r]) for k in r[0] if k}
    d['dep'] = 1e6*d['rp/rs']**2; d['err'] = 1e6*2*d['rp/rs']*0.5*(d['rp/rs_err_low'] + d['rp/rs_err_hih']); return d
def cat(*ds):
    o = {k: np.concatenate([d[k] for d in ds]) for k in ('wave', 'wave_low', 'wave_hig', 'dep', 'err')}
    i = np.argsort(o['wave']); return {k: v[i] for k, v in o.items()}
REF = {'SOSS': cat(rd('NIRISS_SOSS_Order2/R100.csv'), rd('NIRISS_SOSS_Order1/R100.csv')),
       'G395H': cat(rd('NIRSpec_G395H_NRS1/R100.csv'), rd('NIRSpec_G395H_NRS2/R100.csv'))}
def onto(ref, lo, hi):
    """reference averaged over [lo, hi] (overlap-weighted R100 bins); nan unless >= 80 % of the bin is covered"""
    ov = np.clip(np.minimum(hi, ref['wave_hig']) - np.maximum(lo, ref['wave_low']), 0, None)
    if ov.sum() < 0.8*(hi - lo): return np.nan, np.nan
    w = ov/ov.sum(); return (w*ref['dep']).sum(), np.sqrt((w**2*ref['err']**2).sum())
cm = rd('NIRSpec_PRISM/bins_scale1.csv')
z = np.load('runs/prism_multi/pipeline/calib/full_wasp39.npz'); m = z['good'] & np.isfinite(z['depth|zcal'][:, 0])
w = z['wl'][m]; mid = 0.5*(w[1:] + w[:-1])
ours = dict(wave=w, wave_low=np.r_[w[0] - (mid[0] - w[0]), mid], wave_hig=np.r_[mid, w[-1] + (w[-1] - mid[-1])],
            dep=z['depth|zcal'][m, 0], err=0.5*(z['depth|zcal'][m, 1] + z['depth|zcal'][m, 2]))
P = {'Carter & May PRISM': (cm, '0.45', 's'), 'ours, version 4': (ours, 'C0', 'o')}
fig, axs = plt.subplots(2, 1, figsize=(13, 8.5))
for ax, rn in zip(axs, ['SOSS', 'G395H']):
    ref = REF[rn]
    for k, (name, (p, c, mk)) in enumerate(P.items()):
        r = np.array([onto(ref, a, b) for a, b in zip(p['wave_low'], p['wave_hig'])])
        d = p['dep'] - r[:, 0]; e = np.sqrt(p['err']**2 + r[:, 1]**2); s = np.isfinite(d)
        wt = 1/e[s]**2; mu = (d[s]*wt).sum()/wt.sum(); chi = np.mean(((d[s] - mu)/e[s])**2)
        lab = f'{name} - {rn}: mean {mu:+.0f} ppm, rms {np.std(d[s]):.0f}, chi2/n about mean {chi:.2f} (n={s.sum()})'
        print(lab, '| median err', round(np.median(e[s])))
        ax.errorbar(p['wave'][s] + 0.006*(k - 0.5), d[s], e[s], fmt=mk, ms=3.2, lw=0.6, color=c,
                    mfc='none' if k == 0 else c, label=lab, zorder=3 + k)
        # 0.25 um weighted means
        edges = np.arange(np.floor(p['wave'][s].min()*4)/4, p['wave'][s].max() + 0.25, 0.25)
        bx, by, be = [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            q = s & (p['wave'] >= a) & (p['wave'] < b)
            if q.sum() >= 2:
                ww = 1/e[q]**2; bx.append(0.5*(a + b)); by.append((d[q]*ww).sum()/ww.sum()); be.append(1/np.sqrt(ww.sum()))
        ax.errorbar(np.array(bx) + 0.02*(k - 0.5), by, be, xerr=0.125, fmt='D' if k else 's', ms=6, lw=1.6, capsize=0,
                    color='0.15' if k == 0 else 'navy', mfc='white' if k == 0 else 'navy', zorder=6,
                    label=f'{name}: weighted mean per 0.25 um')
    ax.axhline(0, color='k', lw=0.7)
    ax.set_ylabel(f'PRISM - {rn} (ppm)')
    ax.set_xlim(*( (0.58, 2.85) if rn == 'SOSS' else (2.7, 5.2)))
    lim = 700 if rn == 'SOSS' else 1300; ax.set_ylim(-lim, lim)
    ax.legend(fontsize=7.5, frameon=False, loc='upper left' if rn == 'SOSS' else 'lower left')
    ax.set_title(f'WASP-39 b: NIRSpec PRISM minus NIRISS SOSS (orders 1+2)' if rn == 'SOSS' else
                 'WASP-39 b: NIRSpec PRISM minus NIRSpec G395H (NRS1+NRS2)', fontsize=10.5)
    ax.set_xlabel('wavelength (um)')
fig.text(0.5, 0.003, 'SOSS and G395H: Carter & May 2024 R100 spectra (fixed limb darkening), averaged over each PRISM bin. Depths not offset.',
         ha='center', fontsize=8, color='0.3')
plt.tight_layout(rect=(0, 0.015, 1, 1)); plt.savefig('runs/prism_multi/pipeline/calib/wasp39_prism_minus_soss_g395h.png', dpi=140); plt.savefig('prism_multi/doc/model_overview/wasp39_prism_minus_soss_g395h.png', dpi=140)
