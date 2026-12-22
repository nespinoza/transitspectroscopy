"""WASP-39 b PRISM: rates from the zero group and the group differences with weights calibrated on transits (variant
'chresprw' of wasp39_prism_chresp.sh) against the JWST ramp fit of the same corrected ramps ('chresp'), version 4 of the
research pipeline and the other instruments (Carter & May 2024).

Panels: (1) weight of the zero group, and of the last group difference with weight, of each column's brightest pixel;
(2) depth, read weights minus JWST ramp fit, paired on the light-curve ratio; (3) depths minus the other instruments;
(4) reset level of the trace rows over the exposure. 'reset not corrected' puts back what the correction of the reset
level took from the box sums (from the saved weights and levels), so its effect on the depths can be read alone.
  python wasp39/wasp39_readweights_compare.py   (from validation/, after both variants)
Output: runs/wasp39/prism_chresp/readweights_compare.png, .txt, spectrum_chresprw_<box|opt|nodrift>.npz
"""
import csv
import glob
import os
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

O = 'runs/wasp39/prism_chresp/'
T = 'runs/prism_multi/external/carter_may/4_TRANSMISSION_SPECTRA/Fixed_LimbDarkening/'
SKIP, GROUP_TIME, RADIUS = 1000, 0.226, 10
MOVED = '19752,19753,19755,19756,19757,19761'                    # after SKIP: the star briefly moved
BANDS = ((0.6, 0.9), (0.9, 1.0), (1.0, 1.3), (1.3, 1.5), (1.5, 2.0), (2.0, 2.7), (2.7, 3.5), (3.5, 4.2), (4.2, 5.3))
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def files(variant, kind):
    f = sorted(glob.glob(O + f'spec_{variant}_{kind}_seg00?_?????.npz'))
    assert len(f) == 24, (variant, kind, len(f))
    return f


def fit(out, spectra, reference):
    if not os.path.exists(out) or os.path.getmtime(out) < max(map(os.path.getmtime, spectra + reference)):
        subprocess.run([sys.executable, 'wasp39/wasp39_spectrum.py', 'prism', out] + spectra
                       + ['--edges', ','.join(f'{e:.8f}' for e in EDGES), '--skip', str(SKIP), '--drop', MOVED,
                          '--reference'] + reference, check=True)
    return np.load(out)


def rd(f):
    r = list(csv.DictReader(open(T + f)))
    d = {k: np.array([float(x[k]) if x[k] else np.nan for x in r]) for k in r[0] if k}
    d['dep'] = 1e6*d['rp/rs']**2
    d['err'] = 1e6*2*d['rp/rs']*0.5*(d['rp/rs_err_low'] + d['rp/rs_err_hih'])
    return d


EDGES = np.load(O + 'spectrum_chresp_box.npz')['edges']
diag = [np.load(O + '{}/readweights_{}.npz'.format(*f[:-4].split('_')[-2:])) for f in files('chresprw', 'box')]
drift = np.concatenate([d['drift'] for d in diag])
w = diag[0]['weights']
assert all(np.array_equal(d['weights'], w) for d in diag)           # one set for the exposure
ratio = float(diag[0]['ratio'])
nodrift = []
for f, d in zip(files('chresprw', 'box'), diag):
    z = dict(np.load(f))
    x, rows = z['x'].astype(int), np.arange(w.shape[1])[:, None]
    ap = np.abs(rows - z['trace'][None]) <= RADIUS
    z['spectra'] = z['spectra'] + (d['drift'] @ (w[0][:, x]*ap)/ratio/GROUP_TIME).astype(np.float32)
    g = f.replace('chresprw_box', 'chresprw_nodrift')
    np.savez(g, **{k: z[k] for k in ('times', 'wavelengths', 'spectra', 'spectra_err', 'x', 'trace')})
    nodrift.append(g)

runs = {'box, JWST ramp fit': np.load(O + 'spectrum_chresp_box.npz'),
        'optimal, JWST ramp fit': np.load(O + 'spectrum_chresp_opt.npz'),
        'box, read weights': fit(O + 'spectrum_chresprw_box.npz', files('chresprw', 'box'), files('chresp', 'box')),
        'optimal, read weights': fit(O + 'spectrum_chresprw_opt.npz', files('chresprw', 'opt'), files('chresp', 'opt')),
        'box, reset not corrected': fit(O + 'spectrum_chresprw_nodrift.npz', nodrift, files('chresprw', 'box'))}
ta, tb = (np.load(files(v, 'box')[0])['trace'] for v in ('chresp', 'chresprw'))
log(f'zero group ratio {ratio:.5f}; trace, read weights minus JWST ramp fit: median {np.nanmedian(tb - ta):+.3f}, '
    f'largest {np.nanmax(np.abs(tb - ta)):.3f} pixels')
log('white-light depth (ppm): ' + '; '.join(f'{k} {1e6*z["white"][0]:.0f} +- {1e6*z["white"][1]:.0f}' for k, z in runs.items()))
for k, against in (('box, read weights', 'JWST ramp fit'), ('optimal, read weights', 'JWST ramp fit'),
                   ('box, reset not corrected', 'corrected')):
    z = runs[k]
    c, dd, de = z['centres'], 1e6*z['diff'], 1e6*z['differr']
    log(f'\n{k} minus {against}, paired: white {1e6*z["whitediff"][0]:+.0f} +- {1e6*z["whitediff"][1]:.0f} ppm; weighted means: ' + '; '.join(
        f'{a}-{b} um {np.nansum((dd/de**2)[j])/np.nansum(1/de[j]**2):+.0f} +- {np.nansum(1/de[j]**2)**-.5:.0f}'
        for a, b in BANDS for j in [(c > a) & (c < b)]))
for k in ('box', 'optimal'):
    e = runs[f'{k}, read weights']['error']/runs[f'{k}, JWST ramp fit']['error']
    c = runs[f'{k}, read weights']['centres']
    log(f'{k}: depth error, read weights / JWST ramp fit, median: ' + '; '.join(
        f'{a}-{b} um {np.nanmedian(e[(c > a) & (c < b)]):.2f}' for a, b in BANDS))

series = {k: (z['centres'], 1e6*z['depth'], 1e6*z['error']) for k, z in runs.items()}
z = np.load('runs/prism_multi/pipeline/calib/full_wasp39.npz')
m = z['good'] & np.isfinite(z['depth|zcal'][:, 0])
v = z['depth|zcal'][m]
v = v*(1e6 if np.nanmedian(v[:, 0]) < 1 else 1)
series['version 4 (plain sum)'] = (z['wl'][m], v[:, 0], 0.5*(v[:, 1] + v[:, 2]))
inst = [('NIRISS_SOSS_Order2', 'SOSS order 2'), ('NIRISS_SOSS_Order1', 'SOSS order 1'), ('NIRCam_F322W2', 'NIRCam F322W2'),
        ('NIRSpec_G395H_NRS1', 'G395H NRS1'), ('NIRSpec_G395H_NRS2', 'G395H NRS2')]
log(f'\n{"spectrum":26s} {"instrument":14s}   n  offset (ppm)   rms  chi2/n about offset')
diffs = {}
for k, (c, d_, e) in series.items():
    for n, lab in inst:
        o = rd(f'{n}/R100.csv')
        j = np.isfinite(d_) & np.isfinite(e) & (c > o['wave_low'].min()) & (c < o['wave_hig'].max())
        x = d_[j] - np.interp(c[j], o['wave'], o['dep'])
        s = np.hypot(e[j], np.interp(c[j], o['wave'], o['err']))
        mu, mue = (x/s**2).sum()/(1/s**2).sum(), (1/s**2).sum()**-0.5
        diffs[(k, n)] = (c[j], x, s)
        log(f'{k:26s} {lab:14s} {j.sum():3d}  {mu:+5.0f} +- {mue:3.0f}   {np.std(x - mu):4.0f}  {np.mean(((x - mu)/s)**2):.2f}')
log('\nminus version 4 (its bins interpolated), weighted mean (ppm):')
c4, d4, e4 = series['version 4 (plain sum)']
for k in list(runs):
    c, d_, e = series[k]
    x, s = d_ - np.interp(c, c4, d4, left=np.nan, right=np.nan), np.hypot(e, np.interp(c, c4, e4))
    log(f'{k:26s} ' + '; '.join(f'{a}-{b} um {np.nansum((x/s**2)[j])/np.nansum((np.isfinite(x)/s**2)[j]):+.0f}'
                                for a, b in BANDS for j in [(c > a) & (c < b)]))
t = np.concatenate([np.load(f)['times'] for f in files('chresprw', 'box')])
peak = np.argsort(-(np.load(O + 'state_exposure.npz')['median_ramp'][0]), axis=0)[0]
rows = np.argsort(-np.bincount(peak[8:-8], minlength=w.shape[1]))[:4]
hours = (t - t[0])*24
tt = (t - 2459771.335647)*24
inn, out = np.abs(tt) < 1.0, (np.abs(tt) > 1.6) & (np.arange(len(t)) > SKIP)
log('\nreset level (DN), in transit minus out of it after a straight line in time, per row: ' + ' '.join(
    f'{r}:{(drift[inn, r] - np.polyval(p, hours[inn])).mean():+.2f}' for r in range(w.shape[1])
    for p in [np.polyfit(hours[out], drift[out, r], 1)]))

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(4, 1, figsize=(11, 14), gridspec_kw=dict(hspace=0.35))
z = np.load(files('chresprw', 'box')[0])
x, wl = z['x'].astype(int), z['wavelengths']
W = w[:, peak[x], x]
ax[0].plot(wl, W[0], '-', lw=1.2, color='#c8501e', label='zero group')
ax[0].plot(wl, W[1], '-', lw=1.2, color='#1f5fa8', label='first group difference')
ax[0].plot(wl, W[2:].sum(0), '-', lw=1.2, color='0.55', label='later group differences')
ax[0].set_ylabel('weight')
ax[0].legend(frameon=False, fontsize=8)
ax[0].set_title("Weights of each column's brightest pixel: the brighter it is, the more its rate rests on the zero group", loc='left', fontsize=10)
for k, col in (('box', '#1f5fa8'), ('optimal', '#c8501e')):
    q = runs[f'{k}, read weights']
    ax[1].errorbar(q['centres'], 1e6*q['diff'], 1e6*q['differr'], fmt='o', ms=3, lw=0.5, color=col, label=k)
ax[1].axhline(0, color='k', lw=0.6)
ax[1].set_ylim(-900, 900)
ax[1].set_ylabel('depth difference (ppm)')
ax[1].legend(frameon=False, fontsize=8)
ax[1].set_title('Read weights minus JWST ramp fit, same corrected ramps (paired)', loc='left', fontsize=10)
for k, col in (('box, JWST ramp fit', '0.6'), ('box, read weights', '#1f5fa8')):
    for n, lab in inst:
        c, q, s = diffs[(k, n)]
        ax[2].errorbar(c, q, s, fmt='o', ms=3, lw=0.5, color=col, alpha=0.8, label=k if n == inst[0][0] else None)
ax[2].axhline(0, color='k', lw=0.6)
ax[2].set_ylim(-1200, 1200)
ax[2].set_ylabel('PRISM − instrument (ppm)')
ax[2].set_xlabel('wavelength (µm)')
ax[2].legend(frameon=False, fontsize=8)
ax[2].set_title('Against NIRISS SOSS, NIRCam and NIRSpec G395H (Carter & May 2024)', loc='left', fontsize=10)
for r, col in zip(sorted(rows), ('#1f5fa8', '#c8501e', '#2a9d6f', '#8a5fb0')):
    ax[3].plot(hours[::20], drift[::20, r], lw=1, color=col, label=f'row {r}')
ax[3].axvspan(hours[np.abs(tt) < 1.4].min(), hours[np.abs(tt) < 1.4].max(), color='0.92', zorder=0)
ax[3].set_xlabel('time since the start of the exposure (hours; shaded: transit)')
ax[3].set_ylabel('reset level (DN)')
ax[3].legend(frameon=False, fontsize=8, ncol=4)
ax[3].set_title('Reset level of the rows that hold most of the light, from their unlit columns', loc='left', fontsize=10)
fig.savefig(O + 'readweights_compare.png', dpi=140, bbox_inches='tight')
open(O + 'readweights_compare.txt', 'w').write('\n'.join(lines) + '\n')
