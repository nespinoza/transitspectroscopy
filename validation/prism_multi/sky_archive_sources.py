"""What else is in the blank PRISM sky once zodiacal light and the shift of the spectrum are described: the 3.3 um band of
the Galaxy against the dust, and a search for light of the Earth and the Moon.
python prism_multi/sky_archive_sources.py  ->  sky_sources.png, tables (needs sky_archive_pca.py, background_tool_inputs.py)"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr

OUT = 'runs/prism_multi/background'
q, z = np.load(f'{OUT}/sky_pca.npz'), np.load(f'{OUT}/sky_archive.npz')
geo, cal = np.load(f'{OUT}/sky_archive_geometry.npz'), np.load(f'{OUT}/prism_calibration.npz')
W, g, good = q['wave'], q['columns'], z['good']
X = np.array([np.interp(W, W[np.isfinite(v)], v[np.isfinite(v)]) for v in z['spectra'][good][:, g]])
G = {k: geo[k][good] for k in geo.files}
program = np.array([n[2:7] for n in G['names']])
P, mode = np.unique(program), np.array([str(m) for m in z['mode']])[good]
rng = np.random.default_rng(3)
band = lambda v, a, b: np.median(v[..., (W > a) & (W < b)], -1)
level = band(X, 1, 2)
flat = np.nanmedian(cal['flat'][9:21], 0)[g]*1.429            # DN/s per MJy (archive rates carry the gain factor)
to_sky = 1/(flat*cal['pixel_sr'])                             # MJy/sr per DN/s
print('response per MJy/sr at 1.5, 3.3, 5 um:', [round(float(1/np.interp(l, W, to_sky)), 2) for l in (1.5, 3.3, 5)])

# ---- shift of the spectrum: remove it with the derivative of the mean sky
m = X.mean(0)
D = gaussian_filter1d(m, 2, order=1)
C = np.vstack([m, m*q['pcs'][:3], D])
c = np.array([np.linalg.lstsq((C/x).T, np.ones(len(W)), rcond=None)[0] for x in X])
shift = c[:, 4]/np.median(X/m, 1)       # over the level of the visit (PC1 is nearly the mean, so not over c[:, 0])
Y = X - c[:, 4][:, None]*D
def svd(x):
    return np.linalg.svd((x - x.mean(0))/x.mean(0), full_matrices=False)
u, s, v = svd(Y)
print('\nPCA after the shift is removed: variance (%)', (100*s**2/np.sum(s**2))[:7].round(3))
cs = []
for _ in range(20):
    h = np.isin(program, rng.choice(P, len(P)//2, replace=False))
    a, b = svd(Y[h])[2], svd(Y[~h])[2]
    cs.append([np.linalg.norm(b[:7]@a[i]) for i in range(7)])
print('part of each PC found in the first 7 PCs of the other half of the programs', np.median(cs, 0).round(2))

# ---- 3.3 um band
print('\n3.3 um band')
inside, side = (W > 3.2) & (W < 3.5), ((W > 2.9) & (W < 3.12)) | ((W > 3.65) & (W < 3.95))
clean = G['i100'] < np.percentile(G['i100'], 15)              # shape of the sky without the band: the 15 % with least dust
u0, s0, v0 = svd(Y[clean]); B = np.vstack([Y[clean].mean(0), Y[clean].mean(0)*v0[:1]])
bump = np.array([y - np.linalg.lstsq((B[:, side]/y[side]).T, np.ones(side.sum()), rcond=None)[0]@B for y in Y])*to_sky
nu = 2.998e14/W
E = np.array([-np.trapezoid(b[inside]*1e-20*1e9, nu[inside]) for b in bump])   # nW/m2/sr integrated over the band
I = G['i100']; lI = I*1e-20*2.998e14/100*1e6                                # lambda*I(100 um) in uW/m2/sr
err = 1.48*np.median(np.abs(E[clean] - np.median(E[clean])))
print(f'scatter among the least dusty visits {err:.3f} nW/m2/sr')
for a in ('ecl_lat', 'gal_lat', 'i100', 'ebv'):
    x = np.abs(G[a]); print(f'   Spearman band with |{a}| {spearmanr(E, x)[0]:+.2f};  among |b| > 30: {spearmanr(E[np.abs(G["gal_lat"]) > 30], x[np.abs(G["gal_lat"]) > 30])[0]:+.2f}')
for lo, hi in ((0, .6), (.6, 1), (1, 2), (2, 4), (4, 8), (8, 20), (20, 60), (60, 1e9)):
    k = (I >= lo) & (I < hi)
    if k.sum(): print(f'   I100 {lo:4.1f}-{hi:<6.0f} n {k.sum():3d} programs {len(set(program[k])):3d} band median {np.median(E[k]):6.3f} +- {1.25*E[k].std()/k.sum()**.5:.3f}  over lambda*I100 {1e3*np.median(E[k]/lI[k]/1e3):6.2f}e-3')
thin = I < 20
slopes = []
for _ in range(500):
    k = np.concatenate([np.where((program == p) & thin)[0] for p in rng.choice(P, len(P))])
    slopes.append(np.polyfit(lI[k], E[k], 1))
print('   slope of the band against lambda*I100, I100 < 20 MJy/sr, programs resampled: %.2f +- %.2f (nW per uW = 1e-3)' % (np.median(slopes, 0)[0], np.std(slopes, 0)[0]))

# ---- Earth and Moon: where they are with respect to the telescope
def xyz(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat); return np.stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)], -1)
# the sun lies in the plane of the boresight and -V3; a body closer than ~85 deg to the boresight is past the sunshield's edge
print('\nEarth and Moon')
for b in ('earth', 'moon'):
    a = G[f'{b}_angle']; print(f'   {b}: visits closer than 70, 80, 85 deg', [(a < t).sum() for t in (70, 80, 85)], 'programs', [len(set(program[a < t])) for t in (70, 80, 85)])

# templates
t = np.loadtxt('data/prism_sky_archive/mktrans_zm_10_10.dat')
R = np.interp(W, np.arange(.6, 5.4, .1), np.interp(np.arange(.6, 5.4, .1), W, W/np.gradient(W)/2.2))   # about 2.2 columns
T = np.array([np.average(np.interp(np.linspace(w*(1 - 1.5/r), w*(1 + 1.5/r), 400), t[:, 0], t[:, 1], left=1),
                         weights=np.exp(-.5*(np.linspace(-1.5, 1.5, 400)*2.355)**2)) for w, r in zip(W, R)])
bb = lambda k: W**-3/(np.exp(14388/(W*k)) - 1)                     # per frequency
def unit(x): return x/x.max()
sun = bb(5772)
templates = {'Earth, reflected': sun*T**2, 'Earth, thermal': bb(288)*T + bb(225)*(1 - T), 'Moon, thermal 380 K': bb(380)}
use = W > .95                                                      # the transmission starts at 0.9 um
print('\n   templates fitted to each visit with mean + 3 PCs + shift free; amplitude = template at its peak, % of the sky at that wavelength')
Bs = np.vstack([m, m*q['pcs'][:3], D])
fits = {}
for n, tt in templates.items():
    tt = tt/to_sky; i = np.argmax(np.where(use, tt/m, 0)); tt = tt/tt[i]*m[i]
    M = np.vstack([Bs, tt])
    o = tt[use]/m[use] - np.linalg.lstsq((Bs/m)[:, use].T, tt[use]/m[use], rcond=None)[0]@(Bs/m)[:, use]
    f = np.array([np.linalg.lstsq((M/x)[:, use].T, np.ones(use.sum()), rcond=None)[0][-1]/(np.median(x/m)) for x in X])*100
    fits[n] = f
    b = 'moon' if 'Moon' in n else 'earth'; a = G[f'{b}_angle']
    means = np.array([[np.median(f[(a < 80) & (program == p)]) if ((a < 80) & (program == p)).any() else np.nan for p in P],
                      [np.median(f[(a > 90) & (program == p)]) if ((a > 90) & (program == p)).any() else np.nan for p in P]])
    mm, se = np.nanmean(means, 1), np.nanstd(means, 1)/np.isfinite(means).sum(1)**.5
    print(f'   {n:20s} peak {W[i]:.2f} um; part the sky PCs cannot mimic {o.std()/(tt[use]/m[use]).std():.2f}; visit scatter {1.48*np.median(np.abs(f - np.median(f))):.2f} %; '
          f'near (<80 deg) - far (>90): {mm[0]-mm[1]:+.2f} +- {np.hypot(*se):.2f} %; Spearman with angle {spearmanr(f, a)[0]:+.2f}')

# without templates: each column against a smooth zodiacal model + dust + shift + "the body is past the edge"
sl, lon, sa = np.sin(np.radians(np.abs(G['ecl_lat']))), np.abs(G['from_sun_lon'])/90, np.cos(np.radians(G['sun_angle']))
base = [np.ones(len(X)), sl, sl**2, sl**3, sa, sa**2, sa**3, sl*sa, sl**2*sa, sl*sa**2, np.minimum(I, 60)/10, shift, shift**2, (G['mjd'] - 60400)/600, mode == 'NRS_MSASPEC']
def body(b): return G[f'{b}_angle'] < 80
F = np.array(base + [body('earth'), body('moon')], float).T
def solve(k, F=F): return np.linalg.lstsq(F[k]/level[k, None], Y[k]/level[k, None], rcond=None)[0]
b0 = solve(np.arange(len(X)))
model = F@b0
print('\n   smooth model of the level (1-2 um): scatter about it %.1f %%; 4.5-5.2 um %.1f %%' % tuple(100*1.48*np.median(np.abs(r - np.median(r))) for r in (band(Y/model, 1, 2), band(Y/model, 4.5, 5.2))))
boot = np.array([solve(np.concatenate([np.where(program == p)[0] for p in rng.choice(P, len(P))]))[-2:] for _ in range(300)])
bands = [(.7, 1), (1, 1.3), (1.3, 1.5), (1.5, 1.8), (1.8, 2), (2, 2.5), (2.6, 2.9), (3, 3.7), (3.8, 4.1), (4.2, 4.4), (4.5, 5.2)]
print('   light with the body closer than 80 deg, % of the mean sky; bands ' + ' '.join(f'{a}-{b}' for a, b in bands))
for i, n in enumerate(('Earth', 'Moon')):
    x = 100*b0[-2 + i]/m; e = 100*boot[:, i]/m
    print(f'   {n:6s}', ' '.join(f'{band(x, a, b):+.1f}+-{band(e, a, b).std():.1f}' for a, b in bands))
print('   east/west of the Sun (trailing/leading), scatter-free test: data/model, 4.5-5.2 um and 1-2 um')
for n, k in (('lon - sun > 0', G['from_sun_lon'] > 0), ('lon - sun < 0', G['from_sun_lon'] < 0)):
    k = k & (np.abs(G['ecl_lat']) < 30)
    r = [[np.median(band(Y[k & (program == p)]/model[k & (program == p)], a, b)) for p in np.unique(program[k])] for a, b in ((4.5, 5.2), (1, 2))]
    print(f'      {n}: {np.mean(r[0]):.3f} +- {np.std(r[0])/len(r[0])**.5:.3f}, {np.mean(r[1]):.3f} +- {np.std(r[1])/len(r[1])**.5:.3f} ({len(r[0])} programs)')

fig, ax = plt.subplots(2, 3, figsize=(19, 10), constrained_layout=True)
a = ax[0, 0]; a.scatter(G['gwa'][:, 0], shift, s=8, c='k'); a.set(ylim=(-6, 6), xlabel='grating wheel tilt (GWA_XTIL)', ylabel='shift of the sky spectrum (pixels)', title='The slope below 1 um is a shift')
a = ax[0, 1]; a.plot(W, q['pcs'][3], 'k', label='PC4'); n = np.linalg.lstsq(np.vstack([np.ones(len(W)), q['pcs'][:3], D/m]).T, q['pcs'][3], rcond=None)[0]
a.plot(W, n@np.vstack([np.ones(len(W)), q['pcs'][:3], D/m]), 'r', label='mean, PC1-3 and shifted mean sky'); a.legend(); a.set(xlabel='wavelength (um)', ylabel='PC4, fraction of the mean sky')
a = ax[0, 2]; sc = a.scatter(I, E, c=np.abs(G['gal_lat']), s=10); fig.colorbar(sc, ax=a, label='|galactic latitude|'); x = np.geomspace(.3, 100, 50); a.plot(x, 3.5*x*1e-20*2.998e12*1e6, 'r', label='AKARI, optically thin (Tsumura+2013)'); a.legend()
a.set(xscale='log', xlim=(.3, 100), ylim=(-1, np.percentile(E, 98)), xlabel='dust: 100 um (MJy/sr)', ylabel='3.3 um band (nW/m2/sr)')
a = ax[1, 0]
for lo, hi in ((0, .6), (1, 2), (2, 4), (4, 8), (8, 20), (20, 60)):
    k = (I >= lo) & (I < hi); a.plot(W, np.median(bump[k], 0), label=f'I100 {lo}-{hi}, {k.sum()} visits')
a.legend(); a.set(xlim=(2.9, 3.95), ylim=(-.01, .06), xlabel='wavelength (um)', ylabel='sky minus dust-free shape (MJy/sr)')
for a, i, n in ((ax[1, 1], 0, 'Earth'), (ax[1, 2], 1, 'Moon')):
    x, e = 100*b0[-2 + i]/m, 100*boot[:, i].std(0)/m
    a.fill_between(W, x - e, x + e, color='0.8'), a.plot(W, x, 'k'), a.axhline(0, c='0.5'); a.set(xlabel='wavelength (um)', ylabel=f'extra light, {n} within 80 deg (% of mean sky)')
    if i == 0:
        for (l, tt), cl in zip(list(templates.items())[:2], ('C0', 'C3')): y = tt/to_sky/m; a.plot(W, 5*y/y.max(), c=cl, lw=1, label=l + ' (shape, peak 5 %)')
        a.legend()
fig.savefig(f'{OUT}/sky_sources.png', dpi=80)
