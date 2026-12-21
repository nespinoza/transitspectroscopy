"""WASP-39 b: latest PRISM spectrum (version 4, optimal extraction; plain sum kept in flagged bins) against every
Carter & May (2024) instrument spectrum (SOSS o1/o2, NIRCam F322W2, G395H NRS1/2 at R100, and their PRISM)"""
import sys; sys.path.insert(0, 'prism_multi')
import csv, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import flag_pipeline_plots as FP
T = 'runs/prism_multi/external/carter_may/4_TRANSMISSION_SPECTRA/Fixed_LimbDarkening/'
def rd(f):
    r = list(csv.DictReader(open(T + f)))
    d = {k: np.array([float(x[k]) if x[k] else np.nan for x in r]) for k in r[0] if k}
    d['dep'] = 1e6*d['rp/rs']**2; d['err'] = 1e6*2*d['rp/rs']*0.5*(d['rp/rs_err_low'] + d['rp/rs_err_hih']); return d
cm = rd('NIRSpec_PRISM/bins_scale1+dilution.csv')
names = [('NIRISS_SOSS_Order2', 'NIRISS SOSS order 2', '#c0392b'), ('NIRISS_SOSS_Order1', 'NIRISS SOSS order 1', '#e67e22'),
         ('NIRCam_F322W2', 'NIRCam F322W2', '#27ae60'), ('NIRSpec_G395H_NRS1', 'NIRSpec G395H NRS1', '#8e44ad'),
         ('NIRSpec_G395H_NRS2', 'NIRSpec G395H NRS2', '#d81b60')]
oth = {n: rd(f'{n}/R100.csv') for n, _, _ in names}
v = 'wasp39'; z = np.load(f'runs/prism_multi/pipeline/calib/full_{v}.npz'); fits = FP.fits_table(v)
ds = z['depth|zcal']; do = np.full_like(ds, np.nan)
for j in range(len(do)):
    if f'zopt|{j}' in fits: do[j] = fits[f'zopt|{j}']['depth']
m = z['good'] & np.isfinite(ds[:, 0]) & np.isfinite(do[:, 0]); w = z['wl'][m]; fl = z['aff'][m]
es, eo = [0.5*(x[m, 1] + x[m, 2]) for x in (ds, do)]
d = np.where(fl, ds[m, 0], do[m, 0]); e = np.where(fl, es, eo)
fig, ax = plt.subplots(2, 1, figsize=(13, 8.8), sharex=True, gridspec_kw=dict(height_ratios=[2.5, 1.3], hspace=0.05))
rows = []
for n, lab, c in names:
    o = oth[n]
    ax[0].fill_between(o['wave'], (o['dep'] - o['err'])/1e4, (o['dep'] + o['err'])/1e4, color=c, alpha=0.3, lw=0, step='mid')
    ax[0].plot(o['wave'], o['dep']/1e4, color=c, lw=1, drawstyle='steps-mid', label=lab)
    k = (w > o['wave_low'].min()) & (w < o['wave_hig'].max())
    od, oe = np.interp(w[k], o['wave'], o['dep']), np.interp(w[k], o['wave'], o['err'])
    x = d[k] - od; s = np.sqrt(e[k]**2 + oe**2); wt = 1/s**2; mu = (x*wt).sum()/wt.sum(); mue = wt.sum()**-0.5
    chi = np.mean(((x - mu)/s)**2)
    ax[1].errorbar(w[k], x, s, fmt='o', ms=3, lw=0.5, color=c, alpha=0.9)
    ax[1].plot([w[k].min(), w[k].max()], [mu, mu], color=c, lw=2)
    rows.append((lab, w[k].min(), w[k].max(), k.sum(), mu, mue, np.std(x - mu), chi))
ax[0].plot(cm['wave'], cm['dep']/1e4, 's', ms=3.2, mfc='none', mew=0.7, color='0.45', label='Carter & May NIRSpec PRISM', zorder=3)
ax[0].errorbar(w, d/1e4, e/1e4, fmt='o', ms=3, lw=0.7, color='#1f5fa8', label='ours: PRISM version 4, optimal extraction', zorder=5)
ax[0].plot(w[fl], d[fl]/1e4, 'o', ms=6.5, mfc='none', mec='k', mew=0.6, zorder=6, label='flagged bins (plain sum kept)')
ax[0].set_ylabel('transit depth (%)'); ax[0].set_ylim(2.0, 2.36); ax[0].legend(fontsize=8, ncol=3, frameon=False, loc='upper left')
ax[0].set_title('WASP-39 b: our NIRSpec PRISM (no offset applied) vs Carter & May 2024 (fixed limb darkening, R100)', fontsize=11)
ax[1].axhline(0, color='k', lw=0.6); ax[1].set_ylim(-1000, 1000); ax[1].set_ylabel('ours - instrument (ppm)')
ax[1].set_xlabel('wavelength (µm); thick lines: weighted mean offset over each instrument\'s range'); ax[1].set_xlim(0.5, 5.4)
for a in ax: a.grid(alpha=0.25, lw=0.5)
out = 'runs/prism_multi/pipeline/calib/wasp39_all_instruments.png'
plt.savefig(out, dpi=140, bbox_inches='tight'); plt.savefig('prism_multi/doc/model_overview/wasp39_all_instruments.png', dpi=140, bbox_inches='tight')
print(f'{"instrument":22s} range      n   offset (ppm)   rms   chi2/n about offset')
for r in rows: print(f'{r[0]:22s} {r[1]:.2f}-{r[2]:.2f} {r[3]:3d}  {r[4]:+5.0f} ± {r[5]:3.0f}   {r[6]:4.0f}   {r[7]:.2f}')
print('median err ours', np.median(e).round(), '| flagged bins', fl.sum())
