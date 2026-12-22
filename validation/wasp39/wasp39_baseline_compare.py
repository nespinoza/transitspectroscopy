"""WASP-39 b PRISM: how much of the depth offset from version 4 and the other instruments is the baseline of the
light-curve fit. The same spectra (JWST ramp fit or read weights; box or optimal) are fitted with a line, a line plus a
slow exponential settling (version 4's choice) or a parabola (wasp39_spectrum.py --baseline).
  python wasp39/wasp39_baseline_compare.py [fit]   (from validation/; fit: make the missing fits first; the linear ones are
  those of wasp39_optimal_compare.py and wasp39_readweights_compare.py, with the same six integrations left out)
chresprwbg: read weights, pedestal from the rows without starlight, and (optimal) a level per column fitted with the flux.
Output: runs/wasp39/prism_chresp/baseline_compare.png, .txt
"""
import csv
import glob
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

O = 'runs/wasp39/prism_chresp/'
T = 'runs/prism_multi/external/carter_may/4_TRANSMISSION_SPECTRA/Fixed_LimbDarkening/'
INSTRUMENTS = [('NIRISS_SOSS_Order2', 'SOSS order 2', '#c0392b'), ('NIRISS_SOSS_Order1', 'SOSS order 1', '#e67e22'),
               ('NIRCam_F322W2', 'NIRCam F322W2', '#27ae60'), ('NIRSpec_G395H_NRS1', 'G395H NRS1', '#8e44ad'),
               ('NIRSpec_G395H_NRS2', 'G395H NRS2', '#d81b60')]
KINDS = [('linear', 'line', '0.55'), ('settling', 'line + settling', '#1f5fa8'), ('quadratic', 'parabola', '#c9501c')]
BANDS = ((0.6, 0.9), (0.9, 1.3), (1.3, 2.0), (2.0, 2.7), (2.7, 3.5), (3.5, 4.2), (4.2, 5.3))
MOVED = '19752,19753,19755,19756,19757,19761'
lines = []


def log(s=''):
    print(s)
    lines.append(s)


def path(variant, kind):
    return f'{O}spectrum_{variant}{"" if kind == "linear" else "_" + kind}.npz'


def instrument(name):
    rows = list(csv.DictReader(open(f'{T}{name}/R100.csv')))
    d = {k: np.array([float(r[k]) if r[k] else np.nan for r in rows]) for k in rows[0] if k}
    ok = np.isfinite(d['wave']) & np.isfinite(d['rp/rs']) & np.isfinite(d['rp/rs_err_low'])
    lo, hi = d['wave_low'][ok].min(), d['wave_hig'][ok].max()
    return (d['wave'][ok], 1e6*d['rp/rs'][ok]**2, 1e6*d['rp/rs'][ok]*(d['rp/rs_err_low'] + d['rp/rs_err_hih'])[ok], lo, hi)


def average(x, e):
    ok = np.isfinite(x) & np.isfinite(e) & (e > 0)
    x, w = x[ok], 1/e[ok]**2
    mu = (x*w).sum()/w.sum()
    return mu, w.sum()**-0.5, np.std(x - mu), np.mean((x - mu)**2*w)


if 'fit' in sys.argv[1:]:
    for v in ('chresp_box', 'chresprw_box', 'chresp_opt', 'chresprw_opt', 'chresprwbg_box', 'chresprwbg_opt'):
        edges = ','.join(f'{e:.8f}' for e in np.load(path(v.replace('bg', ''), 'linear'))['edges'])
        for kind in ('linear', 'settling', 'quadratic'):
            if glob.glob(path(v, kind)):
                continue
            subprocess.run([sys.executable, 'wasp39/wasp39_spectrum.py', 'prism', path(v, kind),
                            *sorted(glob.glob(f'{O}spec_{v}_seg00?_?????.npz')), '--edges', edges, '--skip', '1000',
                            '--drop', MOVED, '--baseline', kind], check=True)
v4 = np.load('runs/prism_multi/pipeline/calib/full_wasp39.npz')
m = v4['good'] & np.isfinite(v4['depth|zcal'][:, 0])
w4, d4 = v4['wl'][m], v4['depth|zcal'][m]
d4 = d4*(1e6 if np.nanmedian(d4[:, 0]) < 1 else 1)
other = {n: instrument(n) for n, _, _ in INSTRUMENTS}
runs = {}
for v, lab in (('chresp_box', 'box, JWST ramp fit'), ('chresprw_box', 'box, read weights'),
               ('chresp_opt', 'optimal, JWST ramp fit'), ('chresprw_opt', 'optimal, read weights'),
               ('chresprwbg_box', 'box, new pedestal'), ('chresprwbg_opt', 'opt., pedestal + level')):
    for kind, klab, _ in KINDS:
        try:
            z = np.load(path(v, kind))
        except FileNotFoundError:
            continue
        runs[(v, kind)] = z['centres'], 1e6*z['depth'], 1e6*z['error']
        n, r = len(z['white_residuals']), z['white_residuals']
        nb = n//100
        binned = 1e6*np.std(r[:100*nb].reshape(nb, 100).mean(1))
        log(f'{lab:24s} {klab:16s} white {1e6*z["white"][0]:.0f} +- {1e6*z["white"][1]:.0f} ppm; residuals '
            f'{1e6*z["white"][4]:.0f} ppm per integration, {binned:.0f} in bins of 100 (white noise '
            f'{1e5*z["white"][4]:.0f}); n ln(rms^2) {n*np.log(np.var(r)):.0f}')
runs[('version 4', '')] = w4, d4[:, 0], 0.5*(d4[:, 1] + d4[:, 2])
log('\nminus version 4 (ppm, weighted mean per band)\n' + ' '*25 + ''.join(f'{a:.1f}-{b:.1f}'.rjust(9) for a, b in BANDS))
for (v, kind), (w, d, e) in runs.items():
    if kind:
        log(f'{v:15s}{kind:10s}' + ''.join(f'{average((d - np.interp(w, w4, d4[:, 0]))[(w > a) & (w < b)], e[(w > a) & (w < b)])[0]:+9.0f}'
                                           for a, b in BANDS))
log('\noffset from each instrument (ppm; rms about it; chi2/n about it)')
log(' '*25 + ''.join(lab.rjust(22) for _, lab, _ in INSTRUMENTS))
for (v, kind), (w, d, e) in runs.items():
    s = f'{v:15s}{kind:10s}'
    for n, _, _ in INSTRUMENTS:
        ow, od, oe, lo, hi = other[n]
        j = (w > lo) & (w < hi)
        mu, _, rms, chi = average(d[j] - np.interp(w[j], ow, od), np.hypot(e[j], np.interp(w[j], ow, oe)))
        s += f'{mu:+.0f} ({rms:.0f}; {chi:.2f})'.rjust(22)
    log(s)

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(3, 1, figsize=(10, 11), gridspec_kw=dict(hspace=0.35))
for kind, klab, c in KINDS:
    z = np.load(path('chresprwbg_box', kind))
    r, t = z['white_residuals'], 24*(z['times'] - z['times'][0])
    nb = len(r)//200
    ax[0].plot(t[:200*nb].reshape(nb, 200).mean(1), 1e6*r[:200*nb].reshape(nb, 200).mean(1), lw=1.3, color=c, label=klab)
ax[0].axhline(0, color='k', lw=0.6)
ax[0].set_xlabel('time since the first fitted integration (hours)')
ax[0].set_ylabel('data − model (ppm)')
ax[0].set_title('White-light residuals in bins of 200 integrations (box, read weights)', loc='left', fontsize=10)
ax[0].legend(frameon=False)
for a, v, title in ((ax[1], 'chresprwbg_opt', 'Optimal, read weights, minus version 4'), (ax[2], 'chresprwbg_opt', None)):
    for kind, klab, c in KINDS:
        w, d, e = runs[(v, kind)]
        if a is ax[1]:
            a.errorbar(w, d - np.interp(w, w4, d4[:, 0]), e, fmt='o', ms=3, lw=0.6, color=c, label=klab)
        elif kind != 'quadratic':
            for n, lab, _ in INSTRUMENTS:
                ow, od, oe, lo, hi = other[n]
                j = (w > lo) & (w < hi)
                a.errorbar(w[j], d[j] - np.interp(w[j], ow, od), np.hypot(e[j], np.interp(w[j], ow, oe)), fmt='o', ms=3,
                           lw=0.6, color=c, label=klab if n == INSTRUMENTS[0][0] else None)
    a.axhline(0, color='k', lw=0.6)
    a.set_ylim(-800, 800)
    a.set_xlabel('wavelength (µm)')
    a.set_ylabel('depth difference (ppm)')
    a.set_title(title or 'Optimal, read weights, minus SOSS, NIRCam and G395H', loc='left', fontsize=10)
    a.legend(frameon=False, ncol=3)
fig.savefig(O + 'baseline_compare.png', dpi=130, bbox_inches='tight')
open(O + 'baseline_compare.txt', 'w').write('\n'.join(lines) + '\n')
