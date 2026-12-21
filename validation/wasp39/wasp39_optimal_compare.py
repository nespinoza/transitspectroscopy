"""WASP-39 b PRISM from the package's stage 1 with the charge-response step: optimal extraction against the box sum
of the same rates (wasp39_prism_chresp.sh), what the wrong trace of the first run did, and both against the version 4
research pipeline and the other instruments (Carter & May 2024).

Panels: (1) scatter of each column's flux from one integration to the next, optimal / box; (2) depth error per bin;
(3) depth per bin, optimal minus box and earlier trace minus box; (4) depths minus NIRISS SOSS order 1, NIRCam and
G395H.
  python wasp39/wasp39_optimal_compare.py   (from validation/, after wasp39_prism_chresp.sh chresp)
Optimal extraction comes with two kinds of pixel weights: 'opt' from a variance that depends on the light only (the
package's default), 'optvar' from the pixels' own variances (the first version). The six integrations in which the star
moved are left out of every fit but that of the first run.
Output: runs/wasp39/prism_chresp/optimal_compare.png, .txt, spectrum_chresp_<box|opt|optvar>.npz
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
SKIP = 1000
MOVED = [19752, 19753, 19755, 19756, 19757, 19761]             # after SKIP: the star briefly moved on the detector
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def rd(f):
    r = list(csv.DictReader(open(T + f)))
    d = {k: np.array([float(x[k]) if x[k] else np.nan for x in r]) for k in r[0] if k}
    d['dep'] = 1e6*d['rp/rs']**2
    d['err'] = 1e6*2*d['rp/rs']*0.5*(d['rp/rs_err_low'] + d['rp/rs_err_hih'])
    return d


old = np.load(O + 'spectrum_chresp.npz')                       # first run: box, trace of the CRDS run
runs, spec = {'box, earlier trace': old}, {}
for k in ('box', 'opt', 'optvar'):
    files = sorted(glob.glob(O + f'spec_chresp_{k}_seg00?_?????.npz'))
    assert len(files) == 24, len(files)
    out = O + f'spectrum_chresp_{k}.npz'
    if not os.path.exists(out) or os.path.getmtime(out) < max(map(os.path.getmtime, files)):
        subprocess.run([sys.executable, 'wasp39/wasp39_spectrum.py', 'prism', out] + files
                       + ['--edges', ','.join(f'{e:.8f}' for e in old['edges']), '--skip', str(SKIP), '--drop', ','.join(map(str, MOVED))], check=True)
    runs[k] = np.load(out)
    d = [np.load(f) for f in files]
    spec[k] = np.concatenate([z['spectra'] for z in d])[SKIP:]
    spec[k][MOVED] = np.nan
    first = np.cumsum([0] + [len(z['times']) for z in d])
    wl, xcol, trace = d[0]['wavelengths'], d[0]['x'], d[0]['trace']
    assert all(np.array_equal(z['trace'], trace) for z in d)
names = {'box': 'box', 'opt': 'optimal', 'optvar': 'optimal, own variances', 'box, earlier trace': 'box, earlier trace'}
colors = {'box': '#1f5fa8', 'opt': '#c8501e', 'optvar': '#2a9d6f', 'box, earlier trace': '0.55'}

for k, s in spec.items():
    log(f'{names[k]}: columns with a non-finite flux {int((~np.isfinite(np.delete(s, MOVED, 0))).any(0).sum())} of {s.shape[1]}')
scatter = {k: 1.4826*np.nanmedian(np.abs(np.diff(s, axis=0)), axis=0)/np.sqrt(2)/np.nanmedian(s, axis=0) for k, s in spec.items()}
std = {k: np.nanstd(np.diff(s, axis=0), axis=0)/np.sqrt(2)/np.nanmedian(s, axis=0) for k, s in spec.items()}
ratio, rstd = scatter['opt']/scatter['box'], std['opt']/std['box']
bands = ((0.6, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 5.3))
log('column scatter optimal / box, median: ' + '; '.join(
    f'{a}-{b} um {np.nanmedian(ratio[(wl > a) & (wl < b)]):.2f}' for a, b in bands)
    + f'; worst column {np.nanmax(ratio):.2f} (with outliers {np.nanmax(rstd):.2f})')

# steps at the chunk boundaries, in the optimal / box ratio (the transit cancels)
use = np.isfinite(np.delete(spec['box'] + spec['opt'], MOVED, 0)).all(0)
w = np.sum(spec['opt'][:, use], 1, dtype=float)/np.sum(spec['box'][:, use], 1, dtype=float)
w /= np.nanmedian(w)
edge = np.clip(first - SKIP, 0, None)
steps = [np.nanmedian(w[a:b]) - 1 for a, b in zip(edge[:-1], edge[1:]) if b - a > 100]
log('white light optimal / box, median per chunk - 1 (ppm): ' + ' '.join(f'{1e6*x:+.0f}' for x in steps))

log('\nwhite-light depth (ppm): ' + '; '.join(f'{names[k]} {1e6*z["white"][0]:.0f} +- {1e6*z["white"][1]:.0f} (rms {1e6*z["white"][4]:.0f})'
                                         for k, z in runs.items()))
series = {names[k]: (z['centres'], 1e6*z['depth'], 1e6*z['error']) for k, z in runs.items()}
for k, (c, d_, e) in series.items():
    log(f'depth error per bin, median (ppm), {k}: ' + '; '.join(
        f'{a}-{b} um {np.nanmedian(e[(c > a) & (c < b)]):.0f}' for a, b in bands))
for a_, b_ in (('optimal', 'box'), ('optimal, own variances', 'box'), ('box, earlier trace', 'box')):
    c, dd = series[a_][0], series[a_][1] - series[b_][1]
    log(f'{a_} minus {b_} (ppm): ' + '; '.join(
        f'{a}-{b} um median {np.nanmedian(dd[(c > a) & (c < b)]):+.0f}, largest {dd[(c > a) & (c < b)][np.nanargmax(np.abs(dd[(c > a) & (c < b)]))]:+.0f}'
        for a, b in bands))

z = np.load('runs/prism_multi/pipeline/calib/full_wasp39.npz')
m = z['good'] & np.isfinite(z['depth|zcal'][:, 0])
v = z['depth|zcal'][m]
v = v*(1e6 if np.nanmedian(v[:, 0]) < 1 else 1)
series['version 4 (plain sum)'] = (z['wl'][m], v[:, 0], 0.5*(v[:, 1] + v[:, 2]))
inst = [('NIRISS_SOSS_Order2', 'SOSS order 2'), ('NIRISS_SOSS_Order1', 'SOSS order 1'), ('NIRCam_F322W2', 'NIRCam F322W2'),
        ('NIRSpec_G395H_NRS1', 'G395H NRS1'), ('NIRSpec_G395H_NRS2', 'G395H NRS2')]
fine = ((0.7, 0.9), (0.9, 1.0), (1.0, 1.3), (1.3, 1.5), (1.5, 2.0), (2.0, 2.7), (2.7, 3.5), (3.5, 4.2), (4.2, 5.2))
c = runs['box']['centres']
for k in ('opt', 'optvar'):
    dd, wt = 1e6*(runs[k]['depth'] - runs['box']['depth']), 1/runs['box']['error']**2
    log(f'{names[k]} minus box, weighted mean (ppm): ' + '; '.join(
        f'{a}-{b} um {np.nansum((dd*wt)[(c > a) & (c < b)])/np.nansum(wt[(c > a) & (c < b)]):+.0f}' for a, b in fine))
log(f'\n{"spectrum":24s} {"instrument":14s}   n  offset (ppm)   rms  chi2/n about offset')
diffs = {}
for k, (c, d_, e) in series.items():
    for n, lab in inst:
        o = rd(f'{n}/R100.csv')
        j = np.isfinite(d_) & np.isfinite(e) & (c > o['wave_low'].min()) & (c < o['wave_hig'].max())
        x = d_[j] - np.interp(c[j], o['wave'], o['dep'])
        s = np.hypot(e[j], np.interp(c[j], o['wave'], o['err']))
        mu, mue = (x/s**2).sum()/(1/s**2).sum(), (1/s**2).sum()**-0.5
        diffs[(k, n)] = (c[j], x, s)
        log(f'{k:24s} {lab:14s} {j.sum():3d}  {mu:+5.0f} +- {mue:3.0f}   {np.std(x - mu):4.0f}  {np.mean(((x - mu)/s)**2):.2f}')

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(4, 1, figsize=(11, 13), sharex=True, gridspec_kw=dict(hspace=0.25, height_ratios=[1, 1, 1.2, 1.4]))
ax[0].plot(wl, ratio, '.', ms=3, color=colors['opt'])
ax[0].axhline(1, color='k', lw=0.6)
ax[0].set_ylabel('scatter, optimal / box')
ax[0].set_title('Flux scatter per column between integrations: optimal extraction gains where the spectrum is faint', loc='left', fontsize=10)
for k, zz in runs.items():
    ax[1].semilogy(zz['centres'], 1e6*zz['error'], '-', lw=1.2, color=colors[k], label=names[k])
ax[1].set_ylabel('depth error (ppm)')
ax[1].legend(frameon=False, fontsize=8)
ax[1].set_title('Error of the transit depth per bin', loc='left', fontsize=10)
for k in ('optvar', 'opt'):
    ax[2].errorbar(runs[k]['centres'], 1e6*(runs[k]['depth'] - runs['box']['depth']), 1e6*runs[k]['error'], fmt='o', ms=3, lw=0.5,
                   color=colors[k], label=names[k] + ' minus box')
ax[2].axhline(0, color='k', lw=0.6)
ax[2].set_ylim(-900, 900)
ax[2].set_ylabel('depth difference (ppm)')
ax[2].legend(frameon=False, fontsize=8)
ax[2].set_title('Same rates, different extraction (error bars: of the bin depth, larger than the error of the difference)', loc='left', fontsize=10)
for k in ('box', 'opt'):
    for n, lab in inst:
        c, x, s = diffs[(names[k], n)]
        ax[3].errorbar(c, x, s, fmt='o', ms=3, lw=0.5, color=colors[k], alpha=0.8, label=names[k] if n == inst[0][0] else None)
ax[3].axhline(0, color='k', lw=0.6)
ax[3].set_ylim(-1200, 1200)
ax[3].set_ylabel('PRISM − instrument (ppm)')
ax[3].set_xlabel('wavelength (µm)')
ax[3].legend(frameon=False, fontsize=8)
ax[3].set_title('Against NIRISS SOSS, NIRCam and NIRSpec G395H (Carter & May 2024)', loc='left', fontsize=10)
fig.savefig(O + 'optimal_compare.png', dpi=140, bbox_inches='tight')
open(O + 'optimal_compare.txt', 'w').write('\n'.join(lines) + '\n')
