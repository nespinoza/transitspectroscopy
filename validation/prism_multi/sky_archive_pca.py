"""PCA of the 511 blank-sky PRISM spectra (sky_archive_look.py) and what the scores follow (sky_archive_geometry.py).
Centred PCA of the absolute DN/s (components of the sky add), each column over the mean sky so that all wavelengths count.
python prism_multi/sky_archive_pca.py  ->  sky_pca.png, sky_pca.npz, tables"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

OUT = 'runs/prism_multi/background'
z, geo = np.load(f'{OUT}/sky_archive.npz'), np.load(f'{OUT}/sky_archive_geometry.npz')
good, g = z['good'], z['columns']
W = z['wave'][g]
fill = lambda v: np.interp(W, W[np.isfinite(v)], v[np.isfinite(v)])
X = np.array([fill(v[g]) for v in z['spectra'][good]])
names = z['names'][good]
program = np.array([n[2:7] for n in names])
G = {k: geo[k][good] for k in geo.files if k != 'names'}
mode = np.array([str(m) for m in z['mode']])[good]
band = lambda v, a, b: np.median(v[..., (W > a) & (W < b)], -1)


def pca(x, k):
    m = x.mean(0)
    u, s, v = np.linalg.svd((x - m)/m, full_matrices=False)
    v = v*np.sign(np.median(v, 1))[:, None]
    return m, v[:k], s**2/np.sum(s**2)


m, V, var = pca(X, 8)
A = (X - m)/m@V.T
print('variance explained (%):', (100*var[:8]).round(3), ' cumulative', (100*np.cumsum(var[:8])).round(3))

print('\nare the components real? halves of the programs: largest |cosine| of each PC with the PC space of the other half')
rng, cos = np.random.default_rng(1), []
P = np.unique(program)
for _ in range(20):
    h = np.isin(program, rng.choice(P, len(P)//2, replace=False))
    a, b = pca(X[h], 8)[1], pca(X[~h], 8)[1]
    cos.append([np.abs(a[i]@b[i]) for i in range(8)])
print('same-order cosine, median', np.median(cos, 0).round(2))

print('\nleftover with own program left out (% rms over the spectrum, median and 90 %), mean free or fixed to 1')
for k in range(0, 8):
    r = np.zeros_like(X)
    for p in P:
        t = program == p
        mm, vv, _ = pca(X[~t], 8)
        y = (X[t]/mm)
        B = np.vstack([np.ones(len(W)), vv[:k]])
        # relative errors: weight each spectrum by its own size
        r[t] = [np.linalg.lstsq((B/yy).T, np.ones(len(W)), rcond=None)[0]@(B/yy) - 1 for yy in y]
    q = 100*np.sqrt(np.mean(r**2, 1))
    print('mean +', k, 'PCs:', np.percentile(q, [50, 90]).round(2))

print('\nCAL programs with the archive PCs (never in the training set)')
cal = np.load(f'{OUT}/sky_sub512.npz')
CAL = {}
for n, v in zip(cal['names'], cal['sky']):
    if '2024-03-27' in str(n):
        continue
    v = fill((np.nanmedian(v[9:21], 0) - np.nanmedian(np.r_[v[:5], v[24:28]]))[g])
    CAL[str(n)] = v
    q = []
    for k in range(0, 7):
        B = np.vstack([m, m*V[:k]])
        q.append(100*np.sqrt(np.mean((np.linalg.lstsq((B/v).T, np.ones(len(W)), rcond=None)[0]@(B/v) - 1)**2)))
    print(n, 'leftover (%) with mean + 0..6 PCs', np.round(q, 2))

abslat = np.abs(G['ecl_lat'])
other = {'|ecl lat|': abslat, 'ecl lat': G['ecl_lat'], 'sun angle': G['sun_angle'], '|lon-sun|': np.abs(G['from_sun_lon']),
         '|gal lat|': np.abs(G['gal_lat']), 'log E(B-V)': np.log10(G['ebv']), 'log I100': np.log10(G['i100']),
         'earth angle': G['earth_angle'], 'earth lit': G['earth_lit'], 'moon angle': G['moon_angle'], 'moon lit': G['moon_lit'],
         'grating tilt x': G['gwa'][:, 0], 'tilt y': G['gwa'][:, 1], 'date': G['mjd'], 'MSA (1) or not': mode == 'NRS_MSASPEC'}
S = A/(X.mean(1)/m.mean())[:, None]
print('\nSpearman of the score over the level of the sky (shape) with, PC1..6; first column the level at 1-2 um')
for n, v in other.items():
    print(f'{n:16s} {spearmanr(band(X, 1, 2), v)[0]:+.2f}  ' + ' '.join('%+.2f' % spearmanr(S[:, i], v)[0] for i in range(6)))
np.savez(f'{OUT}/sky_pca.npz', wave=W, columns=g, mean=m, pcs=V, scores=A, names=names, var=var)

fig, ax = plt.subplots(4, 4, figsize=(19, 17), constrained_layout=True)
for i in range(4):
    a = ax[i]
    a[0].plot(W, V[i], c='k'), a[0].axhline(0, c='0.7'), a[0].set(ylabel=f'PC{i+1} ({100*var[i]:.2f} %)\nfraction of mean sky', xlabel='wavelength (um)')
    for b, (x, l, c, cl) in zip(a[1:], ((abslat, '|ecliptic latitude| (deg)', G['sun_angle'], 'Sun angle'),
                                        (G['from_sun_lon'], 'ecliptic longitude - Sun (deg)', abslat, '|ecl. lat.|'),
                                        (G['ebv'], 'E(B-V)', np.abs(G['gal_lat']), '|gal. lat.|'))):
        s = b.scatter(x, S[:, i], c=c, s=9)
        fig.colorbar(s, ax=b, label=cl), b.set(xlabel=l, ylabel=f'PC{i+1} score / sky level')
    a[3].set_xscale('log')
fig.savefig(f'{OUT}/sky_pca.png', dpi=80)
