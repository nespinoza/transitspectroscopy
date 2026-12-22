"""TRAPPIST-1 GO 1981 obs 53 (held out of the training) through the package (trappist1_chresp.sh) against the research
pipeline's version 4 ('zcal', plain sum), bin by bin (3 columns). Both light curves of a bin come from the same photons, so
the depth difference is read from their ratio, where the noise they share cancels (flag_pipeline_fit.ratio_depth: linear
trend + the white-light transit shape). Also the scatter of each and the depth over wavelength.
From validation/, PYTHONPATH=prism_multi:  python prism_multi/trappist1_chresp_compare.py"""
import glob
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import flag_pipeline_fit as P

V = 'trappist1_01981o053e04101'
D0 = 'runs/prism_multi/trappist1_chresp/'
BANDS = ((.6, .9), (.9, 1.3), (1.3, 2.), (2., 2.7), (2.7, 3.5), (3.5, 4.2), (4.2, 5.3))
D = P.load(V)
A, sel = P.ratio_design(V, D)
wl, good, bc = D['wlb'], D['good'], D['bc']
F4 = D['F']['zcal' if 'zcal' in D['F'] else 'grow']
nb = len(D['t'])
out = {}
for var in ('chresp_box', 'chresp_opt', 'chresprw_box', 'chresprw_opt'):
    fs = sorted(glob.glob(f'{D0}spec_{var}_seg00?_*.npz'))
    if len(fs) != 12:
        print(var, 'has', len(fs), 'of 12 chunks'); continue
    zs = [np.load(f) for f in fs]
    t = np.concatenate([z['times'] for z in zs])
    s = np.concatenate([z['spectra'] for z in zs]).astype(float)
    x = zs[0]['x'].astype(int)
    full = np.full((len(t), 512), np.nan); full[:, x] = s
    k = len(t)//20*20
    tb = t[:k].reshape(-1, 20).mean(1)
    fb = np.nanmedian(full[:k].reshape(-1, 20, 512), 1)
    off = (tb[:nb] - D['t'][:len(tb)]) if len(tb) >= nb else None
    if off is None or np.ptp(off)*86400 > 5:
        i = [int(np.argmin(abs(tb - a))) for a in D['t'] + (np.median(tb) - np.median(D['t']))]
        print(var, len(t), 'integrations;', len(tb), 'blocks matched to', nb)
        fb = fb[i]
    F = fb[:nb][:, bc].sum(-1)
    d, e, a, a4, sc, sc4, w = (np.full(len(wl), np.nan) for _ in range(7))
    for j in np.where(good & (wl > .55) & (wl < 5.35))[0]:
        y, y4 = F[sel, j], F4[sel, j]
        if not (np.isfinite(y).all() and np.isfinite(y4).all()):
            continue
        r = P.ratio_depth(y/y4, A)
        d[j], e[j] = r[0], r[1]*r[2]
        a[j], _, _, sc[j] = P.ratio_depth(y, A)
        a4[j], u, b, sc4[j] = P.ratio_depth(y4, A)
        w[j] = 1/(u*b)**2
    out[var] = dict(d=d, e=e, depth=a, depth4=a4, scatter=sc, scatter4=sc4, w=w)
    print(f'\n{var} minus version 4 (ppm; weighted by version 4\'s errors), scatter ratio, rms of single bins, their error')
    for lo, hi in BANDS:
        g = (wl > lo) & (wl < hi) & np.isfinite(d) & (e > 0)
        W = w[g]/w[g].sum()
        print(f'  {lo}-{hi} um {(W*d[g]).sum():+6.0f} +- {np.sqrt((W**2*e[g]**2).sum()):3.0f}   {np.median(sc[g]/sc4[g]):.2f}'
              f'   {np.std(d[g]):4.0f}  {np.median(e[g]):4.0f}   worst {d[g][np.argmax(abs(d[g]))]:+5.0f} at '
              f'{wl[g][np.argmax(abs(d[g]))]:.2f} um; depth {(W*a[g]).sum():5.0f} against {(W*a4[g]).sum():5.0f} +- {W.max()and 1/np.sqrt(w[g].sum()):3.0f}')
np.savez(D0 + 'compare.npz', wl=wl, **{f'{v}|{k}': q for v, o in out.items() for k, q in o.items()})
fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
for v, c in (('chresprw_opt', 'C0'),):
    if v in out:
        o = out[v]; er = 1/np.sqrt(o['w'])
        ax[0].errorbar(wl, o['depth4'], er, fmt='o', ms=3, c='0.6', label='version 4 (plain sum)')
        ax[0].errorbar(wl, o['depth'], er*o['scatter']/o['scatter4'], fmt='o', ms=3, c=c, label='package (optimal, read weights)')
        ax[1].errorbar(wl, o['d'], o['e'], fmt='o', ms=3, c=c)
        ax[0].set_ylim(np.nanpercentile(o['depth4'], 3) - 500, np.nanpercentile(o['depth4'], 97) + 500)
ax[1].axhline(0, c='k', lw=.8); ax[1].set_ylim(-600, 600)
ax[0].set_ylabel('transit depth (ppm)'); ax[1].set_ylabel('package - version 4 (ppm)'); ax[1].set_xlabel('wavelength (um)')
ax[0].legend(); ax[0].set_title('TRAPPIST-1 h, GO 1981 obs 53: visit not used in the training')
fig.tight_layout(); fig.savefig(D0 + 'compare.png', dpi=130)
