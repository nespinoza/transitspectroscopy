"""WASP-39 b PRISM through the package's stage 1 with the charge-response step (wasp39_prism_chresp.sh): how the
spectrum compares with the CRDS-linearity run, the version 4 research pipeline and the other instruments, and what
fixing the step's state per segment instead of per exposure does.

Panels: (1) depth against wavelength: this run, the CRDS run, version 4 (plain sum) and the Carter & May (2024)
spectra of the other instruments; (2) this run minus each instrument, with weighted mean offsets; (3) per-segment
state minus exposure state, paired on the light-curve ratio; (4) that ratio in white light against time, with the
segment boundaries.
  python wasp39/wasp39_chresp_compare.py   (from validation/)
Output: runs/wasp39/prism_chresp/chresp_compare.png, .txt
"""
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

O = 'runs/wasp39/prism_chresp/'
T = 'runs/prism_multi/external/carter_may/4_TRANSMISSION_SPECTRA/Fixed_LimbDarkening/'
SKIP = 1000
lines = []


def log(s=''):
    print(s)
    lines.append(s)


def rd(f):
    r = list(csv.DictReader(open(T + f)))
    d = {k: np.array([float(x[k]) if x[k] else np.nan for x in r]) for k in r[0] if k}
    d['dep'] = 1e6*d['rp/rs']**2
    d['err'] = 1e6*2*d['rp/rs']*0.5*(d['rp/rs_err_low'] + d['rp/rs_err_hih'])
    return d


names = [('NIRISS_SOSS_Order2', 'NIRISS SOSS order 2', '#c0392b'), ('NIRISS_SOSS_Order1', 'NIRISS SOSS order 1', '#e67e22'),
         ('NIRCam_F322W2', 'NIRCam F322W2', '#27ae60'), ('NIRSpec_G395H_NRS1', 'NIRSpec G395H NRS1', '#8e44ad'),
         ('NIRSpec_G395H_NRS2', 'NIRSpec G395H NRS2', '#d81b60')]
oth = {n: rd(f'{n}/R100.csv') for n, _, _ in names}
runs = {'charge-response step (this run)': np.load(O + 'spectrum_chresp.npz'),
        'CRDS linearity and saturation': np.load('runs/wasp39/prism/spectrum_crds.npz')}
seg = np.load(O + 'spectrum_chrespseg.npz')
v4 = np.load('runs/prism_multi/pipeline/calib/full_wasp39.npz')
m4 = v4['good'] & np.isfinite(v4['depth|zcal'][:, 0])
series = {k: (z['centres'], 1e6*z['depth'], 1e6*z['error']) for k, z in runs.items()}
series['version 4 research pipeline (plain sum)'] = (v4['wl'][m4], v4['depth|zcal'][m4, 0],
                                                    0.5*(v4['depth|zcal'][m4, 1] + v4['depth|zcal'][m4, 2]))
if np.nanmedian(series['version 4 research pipeline (plain sum)'][1]) < 1:
    w_, d_, e_ = series['version 4 research pipeline (plain sum)']
    series['version 4 research pipeline (plain sum)'] = (w_, 1e6*d_, 1e6*e_)

log(f'white-light depth (ppm): ' + '; '.join(f'{k}: {1e6*z["white"][0]:.0f} +- {1e6*z["white"][1]:.0f}'
                                             for k, z in runs.items())
    + f'; per-segment state: {1e6*seg["white"][0]:.0f} +- {1e6*seg["white"][1]:.0f}')
log(f'median depth error per 0.04 um bin (ppm): ' + '; '.join(f'{k}: {np.nanmedian(e):.0f}' for k, (_, _, e) in series.items()))
log(f'\n{"spectrum":42s} {"instrument":22s} range       n  offset (ppm)   rms  chi2/n about offset')
stats = {}
for k, (w, d, e) in series.items():
    ok = np.isfinite(d) & np.isfinite(e)
    for n, lab, c in names:
        o = oth[n]
        j = ok & (w > o['wave_low'].min()) & (w < o['wave_hig'].max())
        od, oe = np.interp(w[j], o['wave'], o['dep']), np.interp(w[j], o['wave'], o['err'])
        x, s = d[j] - od, np.sqrt(e[j]**2 + oe**2)
        wt = 1/s**2
        mu, mue = (x*wt).sum()/wt.sum(), wt.sum()**-0.5
        stats[(k, n)] = (w[j], x, s, mu, mue)
        log(f'{k:42s} {lab:22s} {w[j].min():.2f}-{w[j].max():.2f} {j.sum():3d}  {mu:+5.0f} +- {mue:3.0f}   '
            f'{np.std(x - mu):4.0f}  {np.mean(((x - mu)/s)**2):.2f}')
a, b = runs['charge-response step (this run)'], runs['CRDS linearity and saturation']
dd = 1e6*(a['depth'] - b['depth'])
log('\nthis run minus the CRDS run (ppm), by wavelength range: ' + '; '.join(
    f'{lo:.1f}-{hi:.1f} um: median {np.nanmedian(dd[(a["centres"] > lo) & (a["centres"] < hi)]):+.0f}'
    for lo, hi in ((0.6, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 5.3))))
w4, d4, e4 = series['version 4 research pipeline (plain sum)']
di = np.interp(a['centres'], w4, d4)
x4 = 1e6*a['depth'] - di
log('this run minus version 4 (interpolated; ppm): ' + '; '.join(
    f'{lo:.1f}-{hi:.1f} um: median {np.nanmedian(x4[(a["centres"] > lo) & (a["centres"] < hi)]):+.0f}, scatter '
    f'{1.4826*np.nanmedian(np.abs(x4[(a["centres"] > lo) & (a["centres"] < hi)] - np.nanmedian(x4[(a["centres"] > lo) & (a["centres"] < hi)]))):.0f}'
    for lo, hi in ((0.6, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 5.3))))
sd, se = 1e6*seg['diff'], 1e6*seg['differr']
ok = np.isfinite(sd) & np.isfinite(se) & (se > 0)
log(f'\nper-segment state minus exposure state, paired: white {1e6*seg["whitediff"][0]:+.1f} +- '
    f'{1e6*seg["whitediff"][1]:.1f} ppm; bins: median {np.median(sd[ok]):+.0f} ppm, range {sd[ok].min():+.0f} to '
    f'{sd[ok].max():+.0f}; bins beyond 3 sigma: {(np.abs(sd[ok]/se[ok]) > 3).sum()} of {ok.sum()}; worst '
    + ', '.join(f'{seg["centres"][i]:.2f} um {sd[i]:+.0f}+-{se[i]:.0f}' for i in np.argsort(-np.abs(np.where(ok, sd, 0)))[:5]))

# white-light ratio of the two variants in time
tt, wa, ws, nseg = [], [], [], []
for s in ('001', '002', '003', '004'):
    za, zs = np.load(O + f'spec_chresp_seg{s}.npz'), np.load(O + f'spec_chrespseg_seg{s}.npz')
    cols = np.isfinite(za['spectra']).mean(0) > 0.99
    tt.append(za['times'])
    wa.append(np.nansum(za['spectra'][:, cols], 1))
    ws.append(np.nansum(zs['spectra'][:, cols], 1))
    nseg.append(len(za['times']))
t = np.concatenate(tt)
ratio = np.concatenate(ws)/np.concatenate(wa)
edges = np.cumsum([0] + nseg)
med = [np.median(ratio[max(i, SKIP):j]) for i, j in zip(edges[:-1], edges[1:])]
log('white light, per-segment state / exposure state, median per segment minus 1 (ppm): '
    + ', '.join(f'{1e6*(x - 1):+.0f}' for x in med) + f'; scatter within a segment '
    f'{1e6*1.4826*np.median(np.abs(ratio[edges[1]:edges[2]] - med[1])):.0f} ppm per integration')

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(4, 1, figsize=(12, 14), gridspec_kw=dict(height_ratios=[2.2, 1.5, 1.2, 1.2], hspace=0.32))
for n, lab, c in names:
    o = oth[n]
    ax[0].fill_between(o['wave'], (o['dep'] - o['err'])/1e4, (o['dep'] + o['err'])/1e4, color=c, alpha=0.25, lw=0, step='mid')
    ax[0].plot(o['wave'], o['dep']/1e4, color=c, lw=0.9, drawstyle='steps-mid', label=lab)
sty = {'charge-response step (this run)': dict(fmt='o', color='#1f5fa8', ms=3.5, zorder=5),
       'CRDS linearity and saturation': dict(fmt='s', color='0.45', ms=3, mfc='none', zorder=3),
       'version 4 research pipeline (plain sum)': dict(fmt='^', color='k', ms=3, mfc='none', zorder=4)}
for k, (w, d, e) in series.items():
    ax[0].errorbar(w, d/1e4, e/1e4, lw=0.6, ls='none', label=k, **sty[k])
ax[0].set_ylim(2.0, 2.36)
ax[0].set_xlim(0.5, 5.4)
ax[0].set_ylabel('transit depth (%)')
ax[0].legend(fontsize=7.5, ncol=4, frameon=False, loc='upper left')
ax[0].set_title('WASP-39 b NIRSpec PRISM through stage 1 with the charge-response step (box extraction, no offset applied)',
                loc='left', fontsize=10)
k = 'charge-response step (this run)'
for n, lab, c in names:
    w, x, s, mu, mue = stats[(k, n)]
    ax[1].errorbar(w, x, s, fmt='o', ms=3, lw=0.5, color=c, alpha=0.9)
    ax[1].plot([w.min(), w.max()], [mu, mu], color=c, lw=2)
ax[1].axhline(0, color='k', lw=0.6)
ax[1].set_ylim(-1000, 1000)
ax[1].set_xlim(0.5, 5.4)
ax[1].set_ylabel('this run − instrument (ppm)')
ax[1].set_title('This run minus each instrument (thick lines: weighted mean offset over the instrument\'s range)',
                loc='left', fontsize=10)
ax[2].errorbar(seg['centres'][ok], sd[ok], se[ok], fmt='o', ms=3, lw=0.6, color='#b5532c')
ax[2].axhline(0, color='k', lw=0.6)
ax[2].set_xlim(0.5, 5.4)
ax[2].set_xlabel('wavelength (µm)')
ax[2].set_ylabel('depth difference (ppm)')
ax[2].set_title('State fixed per segment minus per exposure (paired on the light-curve ratio)', loc='left', fontsize=10)
hrs = (t - t[0])*24
nb = 50
tb = hrs[:len(hrs)//nb*nb].reshape(-1, nb).mean(1)
rb = ratio[:len(hrs)//nb*nb].reshape(-1, nb).mean(1)
ax[3].plot(tb, 1e6*(rb - 1), '.', ms=3, color='#b5532c')
for i in edges[1:-1]:
    ax[3].axvline(hrs[i], color='0.5', lw=0.8, ls='--')
ax[3].set_xlabel('time from the start of the exposure (hours); dashed: segment boundaries')
ax[3].set_ylabel('flux ratio − 1 (ppm)')
ax[3].set_title('White light: per-segment state divided by exposure state (bins of 50 integrations)', loc='left', fontsize=10)
fig.savefig(O + 'chresp_compare.png', dpi=140, bbox_inches='tight')
open(O + 'chresp_compare.txt', 'w').write('\n'.join(lines) + '\n')
