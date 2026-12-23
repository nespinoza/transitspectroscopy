"""Is the sky through S1600A1 described by a few fixed curves times an amplitude per visit?
python prism_multi/sky_archive_look.py  ->  runs/prism_multi/background/sky_archive.png, sky_archive.npz
Reads data/prism_sky_archive (sky_archive_fetch.py). A visit counts as blank when the light is even along the slit
in four wavelength bands (a source is not) and three broad colors are within 6 robust sigma of the median (light of
a planet or a nebula fills the slit evenly but has other colors). Neither uses the curves fitted afterwards."""
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

DATA, OUT = 'data/prism_sky_archive', 'runs/prism_multi/background'
SLIT, DARK = slice(27, 39), slice(2, 22)                     # rows of the cutout (940 + these)
W = np.load(f'{OUT}/prism_calibration.npz')['wave']
use = np.where((W > .65) & (W < 5.28))[0]
EVEN = ((.8, 1.2), (1.2, 2), (2, 3.7), (4.3, 5.2))
BANDS = ((.7, 1), (1, 1.5), (1.5, 2), (2, 2.5), (2.5, 3), (3, 3.5), (3.5, 4), (4, 4.5), (4.5, 5), (5, 5.25))
with open(f'{DATA}/list.json') as f:
    listing = json.load(f)
rows = []
for path in sorted(glob.glob(f'{DATA}/jw*.npz')):
    with np.load(path) as z:
        d = np.where(z['DQ'] & 1, np.nan, z['SCI']).astype(float)
        meta = {k: z[k].item() for k in ('DATE-OBS', 'EFFEXPTM', 'GAINFACT', 'TARG_RA', 'TARG_DEC', 'EXP_TYPE')}
    if np.isfinite(d[SLIT][:, use]).mean() < .8:
        continue
    dark = np.nanmedian(d[DARK])
    s = np.nanmedian(d[SLIT], 0) - dark
    noise = 1.25*np.nanstd(np.diff(d[SLIT] - dark, axis=0), axis=0)/2**.5/12**.5
    profile = np.array([np.nanmedian(d[SLIT][:, (W > a) & (W < b)] - dark, 1) for a, b in EVEN])
    rows.append(dict(name=os.path.basename(path)[:-4], s=s, noise=noise, profile=profile, dark=dark, **meta))
print(len(rows), 'exposures read')
S = np.array([r['s'] for r in rows])
P = np.array([r['profile'] for r in rows])
P = P/np.median(P, 2)[..., None]
typical = np.nanmedian(P, 0)
uneven = np.nanmax(np.abs(P/typical - 1), (1, 2))
err = np.array([np.nanmedian(r['noise'][use]/np.abs(r['s'][use])) for r in rows])
blank = (uneven < .06) & (np.nanmin(np.nan_to_num(S[:, use]), 1) > -.02)
print('largest unevenness along the slit, percentiles 10 25 50 75 90:', np.nanpercentile(uneven, [10, 25, 50, 75, 90]).round(3))
print('blank', blank.sum(), 'of', len(rows), '; visits', len({r['name'][:13] for r, b in zip(rows, blank) if b}))
# one spectrum per visit
visits = {}
for i in np.where(blank)[0]:
    visits.setdefault(rows[i]['name'][:13], []).append(i)
names = list(visits)
V = np.array([np.nanmean(S[i], 0) for i in visits.values()])
g = use[(np.isfinite(V[:, use]).mean(0) > .9) & (np.nanmedian(V[:, use], 0) > 0)]


def filled(v):
    """The columns g of a spectrum, bad ones interpolated."""
    v = v[g]
    q = np.isfinite(v)
    return np.interp(W[g], W[g][q], v[q])


def band(v, a, b):
    return np.median(v[..., (W[g] > a) & (W[g] < b)], -1)


def smooth(r):
    return np.stack([band(r, a, b) for a, b in BANDS], -1)


def curves(train, k):
    m = np.median(train/np.median(train, 1)[:, None], 0)
    return m*np.linalg.svd(train/np.median(train, 1)[:, None]/m, full_matrices=False)[2][:k]


def leftover(C, v):
    """Curves fitted to each spectrum of v with free amplitudes, over the spectrum, minus 1."""
    return np.array([np.linalg.lstsq((C/s).T, np.ones(len(s)), rcond=None)[0]@(C/s) - 1 for s in v])


def listing_title(visit):
    return next(v['targprop'] for k, v in listing.items() if k.startswith(visit))


X = np.array([filled(v) for v in V])
level = band(X, 1, 2)
colors_ = np.log(np.clip(np.stack([band(X, a, b)/level for a, b in ((.7, 1), (2, 3), (3, 3.7), (4.3, 5.2))], 1), 1e-9, None))
mid = np.median(colors_, 0)
sigma = 1.48*np.median(np.abs(colors_ - mid), 0)
good = (np.abs(colors_ - mid) < 6*sigma)[:, [0, 1, 3]].all(1)         # 3-3.7 um left free: 3.3 um emission of the Galaxy
# lines of comets and nebulae: a narrow feature away from 3.3 um that two curves leave
quiet = (W[g] > .75) & (W[g] < 5.2) & ((W[g] < 3) | (W[g] > 3.7))
r = np.array([np.convolve(v, np.ones(9)/9, 'same') for v in leftover(curves(X[good], 2), X)])
worst = np.abs(r[:, quiet]).max(1)
lines = good & (worst > np.median(worst[good]) + 6*1.48*np.median(np.abs(worst[good] - np.median(worst[good]))))
print('left out for a feature two curves do not follow:', lines.sum(), [(names[i], listing_title(names[i])) for i in np.where(lines)[0]])
good &= ~lines
program = np.array([n[2:7] for n in names])
kept = np.where(good)[0]
print('visits', len(X), '; with the colors of the sky', good.sum(), 'from', len(set(program[good])), 'programs')
print('level at 1-2 um, DN/s per pixel: 5, 50, 95 %', np.percentile(level[good], [5, 50, 95]).round(2),
      '; at 4.3-5.2 um', np.percentile(band(X, 4.3, 5.2)[good], [5, 50, 95]).round(2))


def line(label, r):
    b = 100*smooth(r)
    print(f'{label:34s} %5.1f %5.1f    ' % tuple(np.percentile(np.sqrt(np.mean(b**2, 1)), [50, 90]))
          + ' '.join('%4.1f' % v for v in np.median(np.abs(b), 0)*1.48))


print('leftover (%): rms over the bands, median visit and 90 %; then robust scatter in each band')
print(' '*50 + ' '.join('%4.1f' % b[0] for b in BANDS))
pairs = [(filled(S[v[0]]), filled(S[v[1]])) for n, v in visits.items() if len(v) > 1 and good[names.index(n)]]
line(f'two exposures of a visit ({len(pairs)}), /1.4', np.array([a/b/np.median(a/b) - 1 for a, b in pairs])/2**.5)
res = {}
for k in (1, 2, 3, 4):
    res[k] = np.full(X.shape, np.nan)
    for p in set(program[kept]):
        test = good & (program == p)
        res[k][test] = leftover(curves(X[good & (program != p)], k), X[test])
    line(f'{k} curves, own program left out', res[k][kept])
cal = np.load(f'{OUT}/sky_sub512.npz')
for n, v in zip(cal['names'], cal['sky']):
    if '2024-03-27' in str(n):
        continue
    v = filled(np.nanmedian(v[9:21], 0) - np.nanmedian(np.r_[v[:5], v[24:28]]))
    for k in (1, 2, 3):
        line(f'CAL {str(n)[-10:]} (ALLSLITS), {k}', leftover(curves(X[good], k), v[None]))
np.savez(f'{OUT}/sky_archive.npz', names=names, spectra=V, good=good, wave=W, columns=g, uneven=uneven, blank=blank,
         curves=curves(X[good], 4), mode=[rows[i[0]]['EXP_TYPE'] for i in visits.values()],
         exposures=[r['name'] for r in rows], date=[rows[i[0]]['DATE-OBS'] for i in visits.values()],
         ra=[rows[i[0]]['TARG_RA'] for i in visits.values()], dec=[rows[i[0]]['TARG_DEC'] for i in visits.values()])
fig, ax = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
blue = level
order = kept[np.argsort(blue[kept])]
colors = plt.cm.viridis(np.linspace(0, .9, len(order)))
for i, c in zip(order, colors):
    ax[0, 0].plot(W[g], X[i], color=c, lw=.5, alpha=.6)
    ax[0, 1].plot(W[g], X[i]/blue[i], color=c, lw=.5, alpha=.6)
for a, k in zip(ax[1], (1, 2)):
    for i, c in zip(order, colors):
        a.plot(W[g], np.convolve(100*res[k][i], np.ones(9)/9, 'same'), color=c, lw=.5, alpha=.6)
    a.axhline(0, color='k', lw=.8)
    a.set_ylim(-25, 25)
    a.set_ylabel(f'{k} curve{"s" if k > 1 else ""} minus data (%)')
ax[0, 0].set_ylabel('sky (DN/s per pixel)')
ax[0, 0].set_yscale('log')
ax[0, 1].set_ylabel('sky / its median at 1-2 um')
ax[0, 1].set_ylim(0, 1.5)
ax[0, 0].set_title(f'{len(kept)} blank visits, purple faint to green bright')
for a in ax.ravel():
    a.set_xlabel('wavelength (um)')
    a.grid(alpha=.25)
fig.savefig(f'{OUT}/sky_archive.png', dpi=110)
