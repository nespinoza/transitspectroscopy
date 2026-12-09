"""Survey of the lamp ramps against a star: flux levels, shape (2 spatial + flux), behaviour in time, cuts.

Lamps (runs/prism_multi/brainstorm/lamp/): FLAT5 = 110 groups x 10 integrations (2024, 2025, 2026),
FLAT4 = 2 groups x 500 integrations (2022 x2, 2023, 2024, 2025, 2026). Star: TRAPPIST-1 1331 o001 (2023),
from the full-frame block products of prism_fetch_full.py (blocks of 20 integrations, 5 groups) and their
per-integration band medians (X2 - X1, Xlast - X1 per row and 16-column band).
Levels X (DN above the reset level) are read - X1 + first gain; the lamp's 1/f and reset level per read are
removed with the median of the dark rows 0-4 of each column (FLAT5 and FLAT4), the star's with its background rows.
  python prism_multi/lamp_survey.py   (from validation/)
Output: prism_multi/doc/lamp_survey/*.png, numbers in lamp_survey.txt
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                        # noqa: E402
import numpy as np                                                     # noqa: E402
from astropy.io import fits                                            # noqa: E402
from scipy.ndimage import median_filter                                # noqa: E402

OUT = Path('prism_multi/doc/lamp_survey')
OUT.mkdir(parents=True, exist_ok=True)
LAMP = 'runs/prism_multi/brainstorm/lamp'
STAR = sorted(glob.glob('runs/prism_multi/full/full_trappist1_1331o001_04101_00001-seg00*.npz'))
TG = 0.22616
HOT = [124, 125, 126, 129, 130, 131, 256, 257, 258]
CAT = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#D55E00']
plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5, 'legend.fontsize': 7.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 110})
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def save(fig, name):
    fig.savefig(OUT/f'{name}.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def bad_cols(n=512):
    m = np.zeros(n, bool)
    m[HOT] = True
    return m


# ---------------------------------------------------------------------------------------------- lamp FLAT5
F5 = {}
for f in sorted(glob.glob(f'{LAMP}/*_01202_*.fits')):
    h = fits.getheader(f)
    if h['LAMP'] != 'FLAT5':
        continue
    ep = h['DATE-OBS'][:4]
    d = fits.getdata(f, 'SCI').astype(np.float32)                         # (10, 110, 32, 512)
    d -= np.median(d[:, :, 0:5], axis=2, keepdims=True)
    dX = np.diff(d, axis=1)                                               # gains 2..110: (10, 109, 32, 512)
    ok = np.abs(dX - median_filter(dX, size=(1, 7, 1, 1), mode='nearest')) < 6*np.maximum(
        1.4826*np.median(np.abs(dX - np.median(dX, axis=1, keepdims=True)), axis=1, keepdims=True), 3)
    late = np.nanmean(np.where(ok[:, 77:], dX[:, 77:], np.nan), axis=1)  # gains 79-110, per integration
    rate = (d[:, -1] - d[:, 1])/108                                       # (10, 32, 512) DN/group, mean gain 3-110
    X = d - (d[:, :1] - rate[:, None])                                    # level above reset
    it = fits.getdata(f, 'INT_TIMES')
    t0 = (it['int_start_MJD_UTC'] - it['int_start_MJD_UTC'][0])*86400
    # group-cadence white light: median over lit pixels of gain / pixel's late gain (cosmic rays masked)
    lit = (rate.mean(0) > 40)
    lit[:, bad_cols()] = False
    lit[:6] = lit[23:] = False
    nrm = np.where(ok, dX/late[:, None], np.nan)[..., lit]               # (10, 109, P)
    wl = np.nanmedian(nrm, axis=2)                                        # (10, 109)
    rlit = rate.mean(0)[lit]
    cls = [(40, 140), (140, 250), (250, 600)]
    wlc = np.array([[np.nanmedian(nrm[i][:, (rlit >= a) & (rlit < b)], axis=1) for a, b in cls] for i in range(10)])
    Xl = X[..., lit]
    # level vs group of the classes
    lev = np.array([[np.median(Xl[i][:, (rlit >= a) & (rlit < b)], axis=1) for a, b in cls] for i in range(10)])
    ratio_maps = {(k, sl.start): np.nanmedian(np.where(ok[:, k], dX[:, k]/late, np.nan)[sl], axis=0)
                  for k, sl in ((0, slice(0, 1)), (0, slice(1, 10)), (10, slice(0, 1)), (40, slice(0, 1)))}
    F5[ep] = dict(rate=rate, X1=X[:, 0], Xlast=X[:, -1], wl=wl, wlc=wlc, lev=lev, t0=t0, lit=lit,
                  ratio=ratio_maps, Xmax=X[0][..., lit].max(), cls=cls,
                  intmean=np.array([np.nanmean(np.where(ok[i], dX[i], np.nan)[..., lit]) for i in range(10)]),
                  # (time since reset, level) samples for the coverage plot, integration 1
                  cov=(np.repeat(np.arange(1, 111)*TG, lit.sum()), X[0][..., lit].ravel()),
                  name=Path(f).name)
    log(f'FLAT5 {ep} {Path(f).name}: rate median {np.median(rate.mean(0)[lit]):.0f}, 99th pct '
        f'{np.percentile(rate.mean(0)[lit], 99):.0f} DN/group; lit pixels {lit.sum()}; '
        f'level at read 110 median {np.median(X[0, -1][lit]):.0f}, max {X[0, -1][lit].max():.0f} DN; '
        f'integration start offsets {np.round(np.diff(t0), 2)} s')
    del d, dX, ok, X, nrm

# ---------------------------------------------------------------------------------------------- lamp FLAT4
SB = np.load(STAR[0])['superbias'].astype(np.float32)
F4 = {}
for f in sorted(glob.glob(f'{LAMP}/*.fits')):
    h = fits.getheader(f)
    if h['LAMP'] != 'FLAT4':
        continue
    ep = f"{h['DATE-OBS']} ({Path(f).name[2:7]})"
    d = fits.getdata(f, 'SCI').astype(np.float32) - SB                    # (500, 2, 32, 512)
    d -= np.median(d[:, :, 0:3], axis=2, keepdims=True)
    g2 = d[:, 1] - d[:, 0]
    rate = np.median(g2, axis=0)
    lit = rate > 2000
    lit[:, bad_cols()] = False
    lit[:6] = lit[23:] = False
    it = fits.getdata(f, 'INT_TIMES')
    t = (it['int_start_MJD_UTC'] - it['int_start_MJD_UTC'][0])*86400
    gl = np.median(g2[:, lit]/rate[lit], axis=1)                          # gain 2 per integration, relative
    x1 = np.median(d[:, 0][:, lit]/rate[lit], axis=1)                     # group 1 (reset level + 1 group of light)
    X2 = d[:, 1] - d[:, 0] + rate                                         # level at read 2 (zero = X1 - gain)
    F4[ep] = dict(rate=rate, lit=lit, gl=gl, x1=x1, t=t, X2=np.median(X2, axis=0), R1=np.median(d[:, 0], axis=0),
                  img1=g2[0]/rate, img2=np.median(g2[1:6], axis=0)/rate, imgL=np.median(g2[-50:], axis=0)/rate,
                  cov=(np.r_[np.full(lit.sum(), TG), np.full(lit.sum(), 2*TG)],
                       np.r_[rate[lit], np.median(X2, axis=0)[lit]]), name=Path(f).name)
    log(f'FLAT4 {ep}: rate median {np.median(rate[lit]):.0f}, 99th pct {np.percentile(rate[lit], 99):.0f}, '
        f'max {rate[lit].max():.0f} DN/group; lit {lit.sum()}; cadence {np.median(np.diff(t)):.3f} s; '
        f'int-1 gain / median {gl[0]:.4f}, ints 2-5 {np.round(gl[1:5], 4)}')
    del d, g2

# ---------------------------------------------------------------------------------------------- star
blks, bgs, iq, imid, nrej = [], [], [], [], []
for f in STAR:
    z = np.load(f)
    blks.append(z['blk'])
    bgs.append(z['bgblk'])
    iq.append(z['intq'][:, 1:3])
    imid.append(z['int_mid'])
    sb = z['superbias']
B = np.concatenate(blks) - np.concatenate(bgs)[:, :, None]                # (nb, 5, 32, 512)
del blks
IQ = np.concatenate(iq)
tmid = np.concatenate(imid)
ts = (tmid - tmid[0])*86400
g = np.diff(B, axis=1)                                                     # gains 2..5
srate = np.median(g[:, 0], axis=0)
SX = B - B[:, :1] + g[:, :1]                                               # levels X1..X5
speak = np.median(SX[:, 4], axis=0)
slit = (srate > 20) & (speak < 30e3)
slit[:, bad_cols()] = False
slit[:6] = slit[23:] = False
sat = speak >= 30e3
nb = len(B)
tb = np.arange(nb)*20*np.median(np.diff(ts))
snrm = g[..., slit]/g[..., slit].mean(1, keepdims=True)                   # (nb, 4, P)
scls = [(20, 400), (400, 2000), (2000, 8000)]
sr = srate[slit]
swl = np.array([[np.median(snrm[b][:, (sr >= a) & (sr < c)], axis=1) for a, c in scls] for b in range(nb)])
slev = np.array([np.median(SX[:, :, slit][:, :, (sr >= a) & (sr < c)], axis=(0, 2)) for a, c in scls])
log(f'star TRAPPIST-1 1331 o001: {nb} blocks of 20 integrations, cadence {np.median(np.diff(ts)):.3f} s; '
    f'gain-2 rate median {np.median(srate[slit]):.0f} (unsaturated lit), max {srate.max():.0f} DN/group; '
    f'{sat.sum()} pixels above 30 kDN at read 5; max level {SX[:, 4].max():.0f}')
# per-integration white light from the band medians (rows 6-24, bands 2-30 of 16 columns)
IQ = IQ - np.median(IQ[:, :, np.r_[0:5, 27:32]], axis=2, keepdims=True)    # 1/f: background rows of each band
wl2 = IQ[:, 0, 6:25, 2:31].sum((1, 2))*16
wlL = IQ[:, 1, 6:25, 2:31].sum((1, 2))*16
curv = wlL/(4*wl2)

# ============================================================================================= figures
eps5 = list(F5)
eps4 = list(F4)
r5 = F5[eps5[1]]['rate'].mean(0)
r4 = F4[eps4[4]]['rate']

# 1. images of the rate, linear and log
fig, ax = plt.subplots(4, 1, figsize=(10, 8.6), constrained_layout=True)
for a, (img, title) in zip(ax, ((r5, f'FLAT5 {eps5[1]}: rate (DN/group), mean of 10 integrations'),
                                (r4, f'FLAT4 {eps4[4]}: rate (DN/group), median of 500 integrations'),
                                (srate, 'TRAPPIST-1 1331 o001: rate (DN/group, gain 2), median of blocks'),
                                (speak, 'TRAPPIST-1: level at read 5 (DN)'))):
    v = np.clip(img, 1, None)
    im = a.imshow(np.log10(v), origin='lower', aspect='auto', cmap='magma',
                  vmin=0, vmax=np.log10(np.percentile(v, 99.9)))
    a.set_title(title, loc='left')
    a.set_ylabel('row')
    fig.colorbar(im, ax=a, pad=0.01, label='log10')
ax[-1].set_xlabel('column')
save(fig, 'f01_images')

# 2. 3-D surfaces
fig = plt.figure(figsize=(11, 9))
for i, (img, title) in enumerate(((r5, f'FLAT5 {eps5[1]} (DN/group)'), (r4, f'FLAT4 {eps4[4]} (DN/group)'),
                                  (srate, 'TRAPPIST-1 gain 2 (DN/group)'), (speak/1e3, 'TRAPPIST-1 read 5 (kDN)'))):
    a = fig.add_subplot(2, 2, i + 1, projection='3d')
    yy, xx = np.mgrid[0:32, 0:512]
    sl = (slice(None), slice(0, 512, 2))
    a.plot_surface(xx[sl], yy[sl], np.clip(img, 0, None)[sl], cmap='magma', rstride=1, cstride=2, linewidth=0,
                   antialiased=False)
    a.set_title(title)
    a.set_xlabel('column')
    a.set_ylabel('row')
    a.view_init(32, -62)
save(fig, 'f02_surfaces')

# 3. flux distributions: rate (DN/s) and level reached
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
bins = np.logspace(1, 5.3, 80)
for i, ep in enumerate(eps5):
    ax[0].hist(F5[ep]['rate'].mean(0)[F5[ep]['lit']]/TG, bins, histtype='step', color=CAT[i], lw=1.4, label=f'FLAT5 {ep}')
for i, ep in enumerate(eps4):
    ax[0].hist(F4[ep]['rate'][F4[ep]['lit']]/TG, bins, histtype='step', color=CAT[i], lw=1, ls='--',
               label=f'FLAT4 {ep[:4]}' if i in (0, 5) else None)
ax[0].hist(srate[(srate > 20)][...]/TG, bins, histtype='stepfilled', color='0.6', alpha=0.6, label='TRAPPIST-1')
ax[0].set_xscale('log')
ax[0].set_xlabel('rate (DN/s), lit pixels')
ax[0].set_ylabel('pixels')
ax[0].legend(frameon=False)
ax[0].set_title('rate distribution', loc='left')
bins2 = np.linspace(0, 65e3, 80)
ax[1].hist(F5[eps5[1]]['Xlast'][0][F5[eps5[1]]['lit']], bins2, histtype='step', color=CAT[1], lw=1.4,
           label='FLAT5: read 110 (24.9 s)')
ax[1].hist(F4[eps4[4]]['X2'][F4[eps4[4]]['lit']], bins2, histtype='step', color=CAT[0], lw=1.4,
           label='FLAT4: read 2 (0.45 s)')
ax[1].hist(speak[srate > 20], bins2, histtype='stepfilled', color='0.6', alpha=0.6, label='TRAPPIST-1: read 5 (1.13 s)')
ax[1].set_yscale('log')
ax[1].set_xlabel('level at the last read (DN)')
ax[1].legend(frameon=False)
ax[1].set_title('highest level reached', loc='left')
# cumulative charge: share of the total signal in pixels above a rate
for lab, rr, c in ((f'FLAT5 {eps5[1]}', r5[F5[eps5[1]]['lit']], CAT[1]), (f'FLAT4 {eps4[4][:4]}', r4[F4[eps4[4]]['lit']], CAT[0]),
                   ('TRAPPIST-1', srate[srate > 20], '0.35')):
    s = np.sort(rr)[::-1]
    ax[2].plot(s/s.max(), np.cumsum(s)/s.sum(), color=c, lw=1.6, label=lab)
ax[2].set_xscale('log')
ax[2].set_xlabel('pixel rate / peak rate')
ax[2].set_ylabel('share of total signal in brighter pixels')
ax[2].legend(frameon=False)
ax[2].set_title('how peaked the scene is', loc='left')
fig.tight_layout()
save(fig, 'f03_distributions')

# 4. cuts across rows (along the slit / cross-dispersion) and across columns (dispersion)
cols = [60, 100, 140, 180, 240, 300, 400]
rows = [9, 12, 14, 15, 16, 18, 21]
fig, ax = plt.subplots(3, 2, figsize=(11, 9))
for j, (img, name) in enumerate(((r5, f'FLAT5 {eps5[1]}'), (r4, f'FLAT4 {eps4[4][:4]}'), (srate, 'TRAPPIST-1'))):
    cm = plt.cm.viridis(np.linspace(0, 0.9, len(cols)))
    for c, k in zip(cm, cols):
        prof = np.median(img[:, k - 2:k + 3], axis=1)
        ax[j, 0].plot(np.arange(32), prof, '-o', ms=2.5, color=c, lw=1.2, label=f'col {k}')
    ax[j, 0].set_yscale('symlog', linthresh=10)
    ax[j, 0].set_title(f'{name}: rate across rows (5-column median)', loc='left')
    ax[j, 0].set_xlabel('row')
    ax[j, 0].set_ylabel('DN/group')
    cm = plt.cm.viridis(np.linspace(0, 0.9, len(rows)))
    for c, r in zip(cm, rows):
        prof = img[r].copy()
        prof[bad_cols()] = np.nan
        ax[j, 1].plot(np.arange(512), prof, color=c, lw=1, label=f'row {r}')
    ax[j, 1].set_yscale('symlog', linthresh=10)
    ax[j, 1].set_title(f'{name}: rate across columns', loc='left')
    ax[j, 1].set_xlabel('column')
ax[0, 0].legend(frameon=False, ncol=2)
ax[0, 1].legend(frameon=False, ncol=2)
fig.tight_layout()
save(fig, 'f04_cuts')

# 4b. normalised row profiles: lamp vs star at the same columns
fig, ax = plt.subplots(1, len(cols), figsize=(12, 2.8), sharey=True)
for a, k in zip(ax, cols):
    for img, lab, c in ((r5, 'FLAT5', CAT[1]), (r4, 'FLAT4', CAT[0]), (srate, 'TRAPPIST-1', '0.3')):
        p = np.median(img[:, k - 2:k + 3], axis=1)
        a.plot(np.arange(32), p/p.max(), '-o', ms=2, lw=1.2, color=c, label=lab)
    a.set_title(f'column {k}')
    a.set_xlabel('row')
    a.set_xlim(4, 27)
ax[0].set_ylabel('rate / column peak')
ax[0].legend(frameon=False)
fig.tight_layout()
save(fig, 'f05_rowprofiles')

# 5. coverage: level against time since reset
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
tb_ = np.r_[np.logspace(np.log10(0.15), np.log10(30), 60)]
lb = np.linspace(0, 60e3, 61)
st_t = np.repeat(np.arange(1, 6)*TG, (srate > 20).sum())
st_x = np.concatenate([np.median(SX[:, k], axis=0)[(srate > 20)] for k in range(5)])
for a, (tt, xx, name) in zip(ax, ((*F5[eps5[1]]['cov'], f'FLAT5 {eps5[1]} (integration 1)'),
                                  (*F4[eps4[4]]['cov'], f'FLAT4 {eps4[4][:4]}'),
                                  (st_t, st_x, 'TRAPPIST-1 (median ramp)'))):
    H, _, _ = np.histogram2d(tt, xx, [tb_, lb])
    a.pcolormesh(tb_, lb, np.log10(np.where(H > 0, H, np.nan)).T, cmap='viridis', shading='auto')
    a.set_xscale('log')
    a.set_title(name, loc='left')
    a.set_xlabel('time since reset (s)')
    a.axvspan(0.15, 1.2, color='0.5', alpha=0.08)
ax[0].set_ylabel('level X (DN)')
fig.tight_layout()
save(fig, 'f06_coverage')

# 6. white light in time: FLAT5 at group cadence, all integrations; FLAT4 per integration; star per integration
fig, ax = plt.subplots(3, 1, figsize=(11, 8.4))
for i, ep in enumerate(eps5):
    E = F5[ep]
    tg = E['t0'][:, None] + np.arange(2, 111)[None]*TG
    ax[0].plot(tg.ravel(), (E['wl']*E['intmean'][:, None]/E['intmean'].mean()).ravel(), '.', ms=1.6, color=CAT[i], label=f'FLAT5 {ep}')
ax[0].set_ylabel('gain / pixel\'s late gain\n(scaled by int mean)')
ax[0].set_xlabel('time since exposure start (s)')
ax[0].set_title('FLAT5: median gain of lit pixels at every group (10 integrations of 110 groups)', loc='left')
ax[0].legend(frameon=False, markerscale=5)
for i, ep in enumerate(eps4):
    E = F4[ep]
    ax[1].plot(E['t'], E['gl'], '-', lw=0.7, color=CAT[i], label=ep)
ax[1].set_ylabel('gain 2 / median')
ax[1].set_xlabel('time since exposure start (s)')
ax[1].set_title('FLAT4: gain 2 (median of lit pixels, each relative to its own median) per integration', loc='left')
ax[1].legend(frameon=False, ncol=3)
ax[2].plot(ts/3600, wl2/np.median(wl2), '.', ms=0.6, color='0.55', label='X2 - X1')
ax[2].plot(ts/3600, wlL/np.median(wlL), '.', ms=0.6, color=CAT[0], label='X5 - X1')
ax[2].set_ylim(0.985, 1.01)
ax[2].set_xlabel('time since exposure start (h)')
ax[2].set_ylabel('white light / median')
ax[2].set_title('TRAPPIST-1 o001: white light per integration (rows 6-24, columns 32-495)', loc='left')
ax[2].legend(frameon=False, markerscale=10)
fig.tight_layout()
save(fig, 'f07_whitelight')

# 6b. the first minutes on one axis
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for i, ep in enumerate(eps5):
    E = F5[ep]
    ax[0].plot(E['t0'] + 55*TG, E['intmean']/E['intmean'][-5:].mean(), '-o', ms=3, color=CAT[i], label=f'FLAT5 {ep} (mean gain per int)')
for i, ep in enumerate(eps4):
    E = F4[ep]
    k = 10
    ax[0].plot(E['t'][:len(E['t'])//k*k].reshape(-1, k).mean(1), E['gl'][:len(E['gl'])//k*k].reshape(-1, k).mean(1)/np.median(E['gl'][-100:]),
               lw=0.9, color=CAT[i], ls='--', label=f'FLAT4 {ep[:4]}' if i in (0, 5) else None)
n = 600
ax[0].plot(ts[:n], wl2[:n]/np.median(wl2[200:2000]), '.', ms=2, color='0.3', label='TRAPPIST-1 X2-X1')
ax[0].set_xlabel('time since exposure start (s)')
ax[0].set_ylabel('relative gain')
ax[0].set_xlim(-5, 420)
ax[0].set_ylim(0.97, 1.03)
ax[0].legend(frameon=False, fontsize=6.5)
ax[0].set_title('first ~7 minutes: lamps vs star', loc='left')
ax[1].plot(ts[:n], curv[:n]/np.median(curv[200:2000]), '.', ms=2, color='0.3')
ax[1].set_xlabel('time since exposure start (s)')
ax[1].set_ylabel('(X5 - X1) / 4 (X2 - X1), relative')
ax[1].set_title('TRAPPIST-1: ramp curvature per integration', loc='left')
fig.tight_layout()
save(fig, 'f08_first_minutes')

# 7. group-difference series of each integration, overplotted
fig, ax = plt.subplots(2, 3, figsize=(11.5, 6.6))
for j, (a_, b_) in enumerate(F5[eps5[1]]['cls']):
    E = F5[eps5[1]]
    cm = plt.cm.viridis(np.linspace(0.15, 0.95, 9))
    for i in range(10):
        ax[0, j].plot(np.arange(2, 111), E['wlc'][i, j], color='k' if i == 0 else cm[i - 1], lw=1.4 if i == 0 else 0.8,
                      label='int 1' if i == 0 else ('ints 2-10 (light to dark)' if i == 9 else None))
    ax[0, j].set_xscale('log')
    ax[0, j].set_title(f'FLAT5 {eps5[1]}: rate {a_}-{b_} DN/group\n(level at read 110: {E["lev"][0, j, -1]/1e3:.0f} kDN)', loc='left')
    ax[0, j].set_xlabel('group')
    ax[0, j].axhline(1, color='0.7', lw=0.6)
ax[0, 0].set_ylabel('gain / pixel\'s late gain (79-110)')
ax[0, 0].legend(frameon=False)
cm = plt.cm.viridis(np.linspace(0.05, 0.95, nb))
for j, (a_, c_) in enumerate(scls):
    for b in range(nb):
        ax[1, j].plot(np.arange(2, 6), swl[b, j], color=cm[b], lw=0.5, alpha=0.6)
    ax[1, j].plot(np.arange(2, 6), swl[0, j], color='k', lw=1.6, label='block 1 (ints 1-20)')
    ax[1, j].set_title(f'TRAPPIST-1: rate {a_}-{c_} DN/group\n(level at read 5: {slev[j, 4]/1e3:.1f} kDN)', loc='left')
    ax[1, j].set_xlabel('group')
    ax[1, j].set_xticks([2, 3, 4, 5])
    ax[1, j].axhline(1, color='0.7', lw=0.6)
ax[1, 0].set_ylabel('gain / mean of gains 2-5')
ax[1, 0].legend(frameon=False)
fig.tight_layout()
save(fig, 'f09_gain_series')

# 7b. same, against level, with the star's groups on the lamp's axis
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
E = F5[eps5[1]]
for j in range(3):
    lv = E['lev'][0, j][1:]
    ax[0].plot(lv/1e3, E['wlc'][0, j], color=CAT[j], lw=1.3, label=f'FLAT5 int 1, rate {E["cls"][j][0]}-{E["cls"][j][1]}')
    ax[0].plot(E['lev'][1:, j, 1:].mean(0)/1e3, E['wlc'][1:, j].mean(0), color=CAT[j], lw=1, ls='--')
for j in range(3):
    ax[0].plot(slev[j, 1:]/1e3, swl.mean(0)[j],
               'o-', color=CAT[3 + j], lw=1.3, ms=4, label=f'TRAPPIST-1, rate {scls[j][0]}-{scls[j][1]}')
ax[0].set_xlabel('level X at the end of the gain (kDN)')
ax[0].set_ylabel('relative gain (each normalised on its own ramp)')
ax[0].legend(frameon=False, fontsize=6.5)
ax[0].set_title('gain against level (dashed: FLAT5 ints 2-10)', loc='left')
for j in range(3):
    ax[1].plot(np.arange(2, 111)*TG, E['wlc'][0, j], color=CAT[j], lw=1.3)
for j in range(3):
    ax[1].plot(np.arange(2, 6)*TG, swl.mean(0)[j], 'o-', color=CAT[3 + j], ms=4)
ax[1].set_xscale('log')
ax[1].set_xlabel('time since reset (s)')
ax[1].set_title('gain against time since reset', loc='left')
fig.tight_layout()
save(fig, 'f10_gain_vs_level_time')

# 8. images of the early-gain ratio (spatial structure of the time term), binned 2 rows x 8 columns
def rebin(m):
    m = m[6:24, :512].reshape(9, 2, 64, 8)
    return np.nanmedian(m, axis=(1, 3))


fig, ax = plt.subplots(4, 1, figsize=(10, 8.2), constrained_layout=True)
E = F5[eps5[1]]
mi = [rebin(np.where(E['lit'], E['ratio'][k], np.nan)) for k in ((0, 0), (0, 1), (10, 0))]
for a, (m, title, lim) in zip(ax, ((mi[0], 'FLAT5 int 1: gain 2 / late gain (binned 2 x 8)', (0.95, 1.3)),
                                   (mi[1], 'FLAT5 ints 2-10: gain 2 / late gain', (0.95, 1.3)),
                                   (mi[2], 'FLAT5 int 1: gain 12 / late gain', (0.95, 1.3)),
                                   (mi[1] - mi[0], 'difference: ints 2-10 minus int 1, gain 2 (persistence of the previous ramp)', (-0.06, 0.06)))):
    im = a.imshow(m, origin='lower', aspect='auto', cmap='viridis' if lim[0] > 0 else 'RdBu_r', vmin=lim[0], vmax=lim[1],
                  extent=(0, 512, 6, 24))
    a.set_title(title, loc='left')
    a.set_ylabel('row')
    fig.colorbar(im, ax=a, pad=0.01)
ax[-1].set_xlabel('column')
save(fig, 'f11_ratio_maps')

# 8a. the same against the pixel's rate
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
rr = E['rate'].mean(0)
bins_r = np.linspace(40, 450, 22)
for (k, lab, c) in (((0, 0), 'int 1, gain 2', CAT[0]), ((0, 1), 'ints 2-10, gain 2', CAT[1]), ((10, 0), 'int 1, gain 12', CAT[2]),
                    ((40, 0), 'int 1, gain 42', CAT[3])):
    v = E['ratio'][k][E['lit']]
    idx = np.digitize(rr[E['lit']], bins_r)
    med = np.array([np.nanmedian(v[idx == i]) if (idx == i).sum() > 20 else np.nan for i in range(1, len(bins_r))])
    ax[0].plot(0.5*(bins_r[1:] + bins_r[:-1]), med, 'o-', ms=3, color=c, label=lab)
ax[0].set_xlabel('pixel rate (DN/group)')
ax[0].set_ylabel('gain / late gain (median in rate bins)')
ax[0].legend(frameon=False)
ax[0].set_title('FLAT5: early gains against the pixel\'s rate', loc='left')
v = (E['ratio'][(0, 1)] - E['ratio'][(0, 0)])[E['lit']]
idx = np.digitize(rr[E['lit']], bins_r)
med = np.array([np.nanmedian(v[idx == i]) if (idx == i).sum() > 20 else np.nan for i in range(1, len(bins_r))])
ax[1].plot(0.5*(bins_r[1:] + bins_r[:-1]), med, 'o-', ms=3, color='0.3')
ax[1].axhline(0, color='0.7', lw=0.6)
ax[1].set_xlabel('pixel rate (DN/group)')
ax[1].set_ylabel('gain 2: ints 2-10 minus int 1')
ax[1].set_title('extra early gain after a previous ramp', loc='left')
fig.tight_layout()
save(fig, 'f11b_ratio_vs_rate')

# 8b. FLAT4 first integration and the star's first block, as images
fig, ax = plt.subplots(3, 1, figsize=(10, 6.4), constrained_layout=True)
E4 = F4[eps4[4]]
for a, (m, title) in zip(ax, ((np.where(E4['lit'], E4['img1'], np.nan), f'FLAT4 {eps4[4][:4]}: integration 1 gain / median'),
                              (np.where(E4['lit'], E4['img2'], np.nan), 'FLAT4: integrations 2-6 gain / median'),
                              (np.where(srate > 200, g[0, 0]/srate, np.nan), 'TRAPPIST-1: block 1 gain 2 / median'))):
    im = a.imshow(m, origin='lower', aspect='auto', cmap='RdBu_r', vmin=0.97, vmax=1.03)
    a.set_ylim(5.5, 23.5)
    a.set_title(title, loc='left')
    a.set_ylabel('row')
    fig.colorbar(im, ax=a, pad=0.01)
ax[-1].set_xlabel('column')
save(fig, 'f12_first_int_maps')

# 9. the earliest reads: (X2 - X1)/X1 against X1, FLAT4 and the star at the same times since reset
E_OLD = np.load('runs/prism_multi/brainstorm/lamp_own_curve.npy')
xg = np.linspace(1, 7e4, 7001)
Ng = xg*(1 + sum(c*(xg/6e4)**(n + 1) for n, c in enumerate(E_OLD)))       # old lamp linearisation Q(X)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
be = np.linspace(0, 30e3, 31)
for i, ep in enumerate(eps4):
    E4 = F4[ep]
    x1 = E4['R1'][E4['lit']]
    rat = (E4['rate'][E4['lit']])/x1
    idx = np.digitize(x1, be)
    med = np.array([np.median(rat[idx == k]) if (idx == k).sum() > 10 else np.nan for k in range(1, len(be))])
    ax[0].plot(0.5*(be[1:] + be[:-1])/1e3, med, '-', lw=1.2, color=CAT[i], label=f'FLAT4 {ep[:4]}')
sx1 = np.median(B[:, 0], axis=0)
srt = srate/np.where(sx1 > 50, sx1, np.nan)
m = (sx1 > 300) & np.isfinite(srt)
m[:, bad_cols()] = False
ax[0].plot(sx1[m]/1e3, srt[m], '.', ms=2.5, color='0.35', label='TRAPPIST-1 pixels')
N1 = np.interp(np.linspace(0, 30e3, 61), xg, Ng)
X2p = np.interp(2*N1, Ng, xg)
X1p = np.linspace(0, 30e3, 61)
ax[0].plot(X1p/1e3, (X2p - X1p)/np.maximum(X1p, 1), 'k--', lw=1, label='old lamp curve, read 1 = 1 group')
ax[0].set_ylim(0.7, 1.1)
ax[0].set_xlabel('level at read 1, X1 (kDN)')
ax[0].set_ylabel('(X2 - X1) / X1')
ax[0].legend(frameon=False, fontsize=6.5, ncol=2)
ax[0].set_title('second gain over first read (0.23 s and 0.45 s after reset)', loc='left')
for i, ep in enumerate(eps4):
    E4 = F4[ep]
    ax[1].hist(E4['R1'][E4['lit']]/1e3, np.linspace(0, 30, 61), histtype='step', color=CAT[i], lw=1)
ax[1].hist(sx1[sx1 > 300]/1e3, np.linspace(0, 30, 61), histtype='stepfilled', color='0.6', alpha=0.6)
ax[1].set_yscale('log')
ax[1].set_xlabel('X1 (kDN)')
ax[1].set_ylabel('pixels')
ax[1].set_title('how many pixels sample each level at read 1', loc='left')
fig.tight_layout()
save(fig, 'f13_read1_read2')

# numbers for the text
for ep in eps5:
    E = F5[ep]
    log(f'FLAT5 {ep}: mean gain per integration / last-5 mean: {np.round(E["intmean"]/E["intmean"][-5:].mean(), 4)}')
    for j, (a_, b_) in enumerate(E['cls']):
        log(f'   class {a_}-{b_}: int 1 gain 2,5,12,42 / late {np.round(E["wlc"][0, j][[0, 3, 10, 40]], 4)}; '
            f'ints 2-10 {np.round(E["wlc"][1:, j].mean(0)[[0, 3, 10, 40]], 4)}; level at reads 2,5,12,42,110 '
            f'{np.round(E["lev"][0, j][[1, 4, 11, 41, 109]]).astype(int)}')
for j, (a_, c_) in enumerate(scls):
    log(f'star class {a_}-{c_}: n {((sr >= a_) & (sr < c_)).sum()}, levels reads 1-5 {np.round(slev[j]).astype(int)}, '
        f'gains 2-5 rel (all blocks) {np.round(swl.mean(0)[j], 4)}, block 1 {np.round(swl[0, j], 4)}')
log(f'star white light X2-X1: first 5 ints / median {np.round(wl2[:5]/np.median(wl2[200:2000]), 4)}; '
    f'curvature first 5 {np.round(curv[:5]/np.median(curv[200:2000]), 4)}')
(OUT/'lamp_survey.txt').write_text('\n'.join(lines) + '\n')
