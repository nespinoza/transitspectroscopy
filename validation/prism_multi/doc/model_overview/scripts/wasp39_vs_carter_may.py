"""WASP-39 b: our PRISM version 4 vs Carter & May (2024) Zenodo spectra"""
import numpy as np, csv, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
T = 'runs/prism_multi/external/carter_may/4_TRANSMISSION_SPECTRA/Fixed_LimbDarkening/'
def rd(f):
    r = list(csv.DictReader(open(T + f)))
    d = {k: np.array([float(x[k]) if x[k] else np.nan for x in r]) for k in r[0] if k}
    d['dep'] = 1e6*d['rp/rs']**2; d['err'] = 1e6*2*d['rp/rs']*0.5*(d['rp/rs_err_low'] + d['rp/rs_err_hih']); return d
cm = rd('NIRSpec_PRISM/bins_scale1+dilution.csv')
cm['depd'] = cm['dep']*cm['dillution']
oth = {n: rd(f'{n}/R100.csv') for n in ['NIRISS_SOSS_Order1', 'NIRISS_SOSS_Order2', 'NIRCam_F322W2', 'NIRSpec_G395H_NRS1', 'NIRSpec_G395H_NRS2']}
z = np.load('runs/prism_multi/pipeline/calib/full_wasp39.npz'); m = z['good'] & np.isfinite(z['depth|zcal'][:, 0])
w = z['wl'][m]; d = z['depth|zcal'][m, 0]; e = 0.5*(z['depth|zcal'][m, 1] + z['depth|zcal'][m, 2])
# match bins by nearest centre
j = np.array([np.argmin(np.abs(cm['wave'] - x)) for x in w])
print('median |centre offset| / bin width', round(float(np.median(np.abs(cm['wave'][j] - w)/(cm['wave_hig'] - cm['wave_low'])[j])), 2))
ok = (w > cm['wave'].min()) & (w < cm['wave'].max())
ci = lambda key: np.interp(w, cm['wave'], cm[key])
cdep, cerr = ci('dep'), ci('err'); sat = ci('satflag') > 0.5
dil = np.interp(w, cm['wave'], np.where(np.isfinite(cm['dillution']), cm['dillution'], np.nan))
dd = d - cdep; ee = np.sqrt(e**2 + cerr**2)
def stats(sel, lab, x=dd):
    s = sel & ok & np.isfinite(x)
    wt = 1/ee[s]**2; mu = (x[s]*wt).sum()/wt.sum(); r = x[s] - mu
    print(f'{lab:34s} n {s.sum():3d}  mean {mu:+6.0f}  rms {np.std(x[s]):5.0f}  chi2/n about mean {np.mean((r/ee[s])**2):5.2f}  median err ours {np.median(e[s]):4.0f} theirs {np.median(cerr[s]):4.0f}')
    return mu
for lo, hi in [(0.6, 5.3), (0.6, 2.1), (2.1, 3.0), (3.0, 4.0), (4.0, 5.3), (4.2, 4.5)]:
    stats((w > lo) & (w < hi), f'ours - CM PRISM {lo}-{hi} um')
stats(sat, 'ours - CM PRISM, their satflag bins')
stats(~sat & (w < 3), 'ours - CM PRISM, unflagged <3 um')
ddd = d - cdep*dil
stats(sat & np.isfinite(ddd), 'ours - CM PRISM+dilution, satflag', ddd)
# against other modes (R100) on our grid
def onto(n):
    o = oth[n]; k = (w > o['wave_low'].min()) & (w < o['wave_hig'].max())
    return k, np.interp(w, o['wave'], o['dep']), np.interp(w, o['wave'], o['err'])
for n in oth:
    k, od, oe = onto(n)
    if k.sum() < 3: continue
    x = d - od; wt = 1/(e[k]**2 + oe[k]**2); mu = (x[k]*wt).sum()/wt.sum()
    y = cdep - od; wt2 = 1/(cerr[k & ok]**2 + oe[k & ok]**2); mu2 = (y[k & ok]*wt2).sum()/wt2.sum()
    print(f'{n:20s} {w[k].min():.2f}-{w[k].max():.2f} um  ours - it {mu:+5.0f} (rms {np.std(x[k]-mu):4.0f})   CM PRISM - it {mu2:+5.0f} (rms {np.std(y[k & ok]-mu2):4.0f})')
# figure
fig, ax = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True, gridspec_kw=dict(height_ratios=[2.4, 1.2]))
cols = {'NIRISS_SOSS_Order1': ('C3', 'SOSS order 1'), 'NIRISS_SOSS_Order2': ('C1', 'SOSS order 2'), 'NIRCam_F322W2': ('C2', 'NIRCam F322W2'),
        'NIRSpec_G395H_NRS1': ('C4', 'G395H NRS1'), 'NIRSpec_G395H_NRS2': ('C5', 'G395H NRS2')}
for n, o in oth.items():
    c, l = cols[n]; ax[0].fill_between(o['wave'], (o['dep'] - o['err'])/1e4, (o['dep'] + o['err'])/1e4, color=c, alpha=0.25, lw=0, step='mid')
    ax[0].plot(o['wave'], o['dep']/1e4, '-', color=c, lw=0.9, drawstyle='steps-mid', label=f'C&M {l} (R100)')
ax[0].errorbar(cm['wave'] + 0.004, cm['dep']/1e4, cm['err']/1e4, fmt='s', ms=3, mfc='none', color='0.35', lw=0.6, label='C&M NIRSpec PRISM (no dilution)')
sd = cm['satflag'] > 0
ax[0].plot(cm['wave'][sd] + 0.004, cm['depd'][sd]/1e4, 'x', ms=4, color='0.15', label='C&M PRISM x dilution (saturated bins)')
ax[0].errorbar(w, d/1e4, e/1e4, fmt='o', ms=3, color='C0', lw=0.7, label='ours, version 4', zorder=5)
ax[0].set_ylabel('transit depth (%)'); ax[0].set_ylim(1.98, 2.38); ax[0].set_xlim(0.5, 5.4); ax[0].legend(fontsize=7.5, ncol=3, frameon=False, loc='upper left')
ax[0].set_title('WASP-39 b: our NIRSpec PRISM (version 4) vs Carter & May 2024 (Zenodo 10161743, fixed limb darkening)')
ax[1].errorbar(w[ok], dd[ok], ee[ok], fmt='o', ms=3, color='C0', lw=0.6, label='ours - C&M PRISM')
x2 = ddd.copy(); x2[~sat] = np.nan
ax[1].plot(w[ok], x2[ok], 'x', ms=4, color='0.15', label='ours - C&M PRISM x dilution')
ax[1].axhline(0, color='k', lw=0.6); ax[1].axvspan(cm['wave'][sd].min() - 0.01, cm['wave'][sd].max() + 0.01, color='0.85', alpha=0.4, lw=0, zorder=0)
ax[1].set_ylabel('difference (ppm)'); ax[1].set_xlabel('wavelength (um); shaded: bins C&M flag as saturated'); ax[1].set_ylim(-900, 900)
ax[1].legend(fontsize=8, frameon=False, loc='lower left', ncol=2)
plt.tight_layout(); plt.savefig('runs/prism_multi/pipeline/calib/wasp39_vs_carter_may.png', dpi=140); plt.savefig('prism_multi/doc/model_overview/wasp39_vs_carter_may.png', dpi=140)
