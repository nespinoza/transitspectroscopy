"""Figure and numbers of the end-to-end WASP-39 b section of the charge-response report, all with the line + settling
baseline (fits: wasp39_baseline_compare.py fit; spectrum_crds_settling.npz: wasp39_spectrum.py --baseline settling on
runs/wasp39/prism/spec_crds_seg00N.npz with the same bins and integrations).
  python wasp39/wasp39_report_figure.py   (from validation/)
Output: runs/wasp39/prism_chresp/report_end_to_end.png
"""
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

O = 'runs/wasp39/prism_chresp/'
T = 'runs/prism_multi/external/carter_may/4_TRANSMISSION_SPECTRA/Fixed_LimbDarkening/'
INSTRUMENTS = [('NIRISS_SOSS_Order2', 'SOSS order 2'), ('NIRISS_SOSS_Order1', 'SOSS order 1'),
               ('NIRCam_F322W2', 'NIRCam F322W2'), ('NIRSpec_G395H_NRS1', 'G395H NRS1'),
               ('NIRSpec_G395H_NRS2', 'G395H NRS2')]
RUNS = [('CRDS linearity and saturation, box', 'spectrum_crds_settling', '#c9501c'),
        ('charge response, box', 'spectrum_chresp_box_settling', None),
        ('charge response + read weights, optimal', 'spectrum_chresprwbg_opt_settling', '#1f5fa8')]


def instrument(name):
    rows = list(csv.DictReader(open(f'{T}{name}/R100.csv')))
    d = {k: np.array([float(r[k]) if r[k] else np.nan for r in rows]) for k in rows[0] if k}
    ok = np.isfinite(d['wave']) & np.isfinite(d['rp/rs']) & np.isfinite(d['rp/rs_err_low'])
    return (d['wave'][ok], 1e6*d['rp/rs'][ok]**2, 1e6*(d['rp/rs']*(d['rp/rs_err_low'] + d['rp/rs_err_hih']))[ok],
            d['wave_low'][ok].min(), d['wave_hig'][ok].max())


other = {n: instrument(n) for n, _ in INSTRUMENTS}
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(3, 1, figsize=(10, 11.5), gridspec_kw=dict(hspace=0.36, height_ratios=[1.5, 1.1, 0.9]))
for i, (n, _) in enumerate(INSTRUMENTS):
    w, d, e, _, _ = other[n]
    ax[0].fill_between(w, (d - e)/1e4, (d + e)/1e4, color='0.72', lw=0, step='mid',
                       label=None if i else 'SOSS, NIRCam, G395H (Carter & May 2024)')
for lab, name, c in RUNS:
    z = np.load(O + name + '.npz')
    w, d, e = z['centres'], 1e6*z['depth'], 1e6*z['error']
    print(f'{lab}: white {1e6*z["white"][0]:.0f} +- {1e6*z["white"][1]:.0f} ppm, tau {24*z["tau"]:.2f} h')
    if c:
        ax[0].errorbar(w, d/1e4, e/1e4, fmt='o', ms=3.2, lw=0.7, color=c, label=lab)
    for i, (n, short) in enumerate(INSTRUMENTS):
        ow, od, oe, lo, hi = other[n]
        j = (w > lo) & (w < hi) & np.isfinite(d)
        x, s = d[j] - np.interp(w[j], ow, od), np.hypot(e[j], np.interp(w[j], ow, oe))
        mu = (x/s**2).sum()/(s**-2).sum()
        print(f'   {short:14s} offset {mu:+5.0f} +- {(s**-2).sum()**-0.5:3.0f}  rms {np.std(x):4.0f}  '
              f'chi2/n {np.mean(((x - mu)/s)**2):.2f}')
        if c:
            ax[1].errorbar(w[j], x, s, fmt='o', ms=3.2, lw=0.7, color=c, label=None if i else lab)
ax[0].set(ylim=(2.0, 2.36), xlim=(0.55, 5.35), xlabel='wavelength (µm)', ylabel='transit depth (%)')
ax[0].legend(frameon=False, loc='upper left')
ax[0].set_title('WASP-39 b, line + settling baseline, no offset applied', loc='left', fontsize=10)
ax[1].axhline(0, color='k', lw=0.7)
ax[1].set(ylim=(-2200, 2600), xlim=(0.55, 5.35), xlabel='wavelength (µm)', ylabel='PRISM − instrument (ppm)')
ax[1].legend(frameon=False, ncol=2, loc='upper left')
ax[1].set_title('Difference from each of the other instruments', loc='left', fontsize=10)
for name, lab, c in (('spectrum_chresprwbg_opt', 'line', '0.5'), ('spectrum_chresprwbg_opt_settling', 'line + settling', '#1f5fa8')):
    z = np.load(O + name + '.npz')
    r, t = z['white_residuals'], 24*(z['times'] - z['times'][0])
    n = len(r)//200
    ax[2].plot(t[:200*n].reshape(n, 200).mean(1), 1e6*r[:200*n].reshape(n, 200).mean(1), color=c, lw=1.5, label=lab)
ax[2].axhline(0, color='k', lw=0.7)
ax[2].set(xlabel='time since the first fitted integration (hours)', ylabel='data − model (ppm)')
ax[2].legend(frameon=False, ncol=2)
ax[2].set_title('White-light residuals, read weights and optimal extraction (means of 200 integrations)', loc='left', fontsize=10)
fig.savefig(O + 'report_end_to_end.png', dpi=130, bbox_inches='tight')
