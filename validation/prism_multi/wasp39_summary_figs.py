"""Figures for the plain-language WASP-39 b summary, from the real data. Run from validation/.
Output: prism_multi/doc/brainstorm/fig_s_*.png, numbers printed for the text.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.ndimage import median_filter

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_colsum_lc as C  # noqa: E402

FIG = Path('prism_multi/doc/brainstorm')
J = Path('runs/wasp39/juliet')
B = 'runs/prism_multi/brainstorm/'
BLUE, ORANGE, TEAL, INK2, GRID, SURFACE = '#2a78d6', '#d9711c', '#2e9e8f', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE, 'font.size': 11,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID,
                     'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'axes.titlesize': 12, 'axes.titlelocation': 'left'})
ramps, times, first, rows, cols, block = C.load_blocks(C.VISITS['wasp39'], 'runs/prism_multi/means')
med = np.median(ramps[first >= 1000], axis=0)
del ramps
wl = C.wavelengths(cols)
L = C.own_curve('lamp')
L24 = C.own_curve('0024')
SC = 6e4
rs = np.abs(rows - 15) <= 5

# 1. what the detector sees
fig, (a, b) = plt.subplots(2, 1, figsize=(11, 5.4), sharex=True, gridspec_kw=dict(height_ratios=[1.5, 1]))
im = a.imshow(med[-1]/1e3, origin='lower', aspect='auto', cmap='Blues', extent=[cols[0], cols[-1], rows[0], rows[-1]], vmin=0, vmax=60)
a.contour(cols, rows, med[-1]/1e3, levels=[53], colors=ORANGE, linewidths=1.3)
a.set_ylabel('detector row')
a.grid(False)
a.set_title('Charge at the last of 5 groups (orange line: 53 kDN, the limit used)')
fig.colorbar(im, ax=a, label='kDN', pad=0.01)
pk = med[:, rs].max(1)
pk = np.maximum(np.maximum(pk, np.roll(pk, 1, 1)), np.roll(pk, -1, 1))
n = (pk < 53e3).sum(0)
b.step(cols, n, where='mid', color=BLUE, lw=2)
b.set_ylabel('usable groups')
b.set_ylim(0, 5.6)
b.set_xlabel('detector column (blue, short wavelengths, on the left)')
fig.colorbar(im, ax=b, pad=0.01).ax.set_visible(False)
sec = b.twiny()
sec.set_xlim(b.get_xlim())
tk = [c for c in (60, 100, 140, 180, 240, 300)]
sec.set_xticks(tk, [f'{wl[np.searchsorted(cols, c)]:.2f} µm' for c in tk])
sec.grid(False)
sec.spines['right'].set_visible(False)
fig.tight_layout()
fig.savefig(FIG/'fig_s_detector.png', dpi=140)
plt.close(fig)
print('two usable groups, columns', cols[n == 2][[0, -1]], 'um', wl[cols.searchsorted(cols[n == 2][[0, -1]])].round(2), 'count', (n == 2).sum())

# 2. pixel against column sum
j = int(np.searchsorted(cols, 110))
t = np.arange(1, 6)
top = np.argsort(med[-1, :, j])[::-1]
print(f'column 110, wavelength {wl[j]:.2f}: pixel at last group {med[:, top[0], j].round(0)}; rows {rows[top[:3]]}')
prof = med[1, rs, j]
print(f'share of the column light in the top 2, 3 pixels at group 2: {np.sort(prof)[-2:].sum()/prof.sum():.2f} {np.sort(prof)[-3:].sum()/prof.sum():.2f}')
sel = (wl > 1.0) & (wl < 2.0)
sh = [np.median(np.sort(med[1, rs][:, q])[-2:].sum()/med[1, rs][:, q].sum()) for q in np.nonzero(sel)[0]]
print(f'1-2 um, median share of the top two pixels {np.median(sh):.2f}')
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
for k, col, lab in ((0, BLUE, 'brightest pixel'), (1, TEAL, 'second brightest'), (2, '#8a5fbf', 'third')):
    a.plot(t, med[:, top[k], j]/1e3, 'o-', color=col, lw=2, label=lab)
a.axhline(53, color=ORANGE, lw=1.2, ls='--')
a.text(1.05, 54.5, '53 kDN', color=INK2)
a.set_xticks(t)
a.set_xlabel('group')
a.set_ylabel('recorded charge (kDN)')
a.set_title(f'Column 110 ({wl[j]:.2f} µm): the pixels, as recorded')
a.legend(loc='lower right')
s = L(med[:, rs, j]).sum(1)
rate = np.diff(np.r_[0, s])
rp = np.diff(np.r_[0, med[:, top[0], j]])
b.plot(t, rp/rp[0], 'o-', color=BLUE, lw=2, label='brightest pixel, recorded')
b.plot(t, rate/rate[0], 's-', color=TEAL, lw=2, label='sum of the column, corrected')
b.axhline(1, color=INK2, lw=1)
b.axvspan(2.5, 5.2, color='#f0efec', zorder=0)
b.text(3.0, 0.1, 'past the limit: not used', color=INK2)
b.set_xticks(t)
b.set_xlim(0.8, 5.2)
b.set_ylim(0, 1.25)
b.set_xlabel('group')
b.set_ylabel('charge gained per group (first = 1)')
b.set_title('The sum keeps its rate longer than the pixel')
b.legend(loc='lower left', bbox_to_anchor=(0, 0.25))
fig.tight_layout()
fig.savefig(FIG/'fig_s_pixel_sum.png', dpi=140)
plt.close(fig)
print('rate pixel', (rp/rp[0]).round(3), 'rate sum', (rate/rate[0]).round(3))

# 3. the curves against lamp data
d = np.load(B + 'lamp_meds.npz')
m = np.mean([d[k] for k in ('2024', '2025', '2026')], axis=0)
rate0 = (m[10] - m[0])/10
X = m - m[0] + rate0
sub = X[:, 10:21, 150:180]
lin = rate0[10:21, 150:180]*(np.arange(110)[:, None, None] + 1)
xs = np.linspace(500, 5e4, 200)
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
bins = np.arange(2e3, 44e3, 2e3)
pts = [np.median((sub/lin)[(sub >= lo) & (sub < lo + 2e3)]) for lo in bins]
a.plot((bins + 1e3)/1e3, 100*(np.array(pts) - 1), 'o', color='#22211f', ms=4, label='in-flight lamp, measured')
a.plot(xs/1e3, 100*(xs/L(xs) - 1), color=BLUE, lw=2, label='curve from the lamp')
a.plot(xs/1e3, 100*(xs/L24(xs) - 1), color=ORANGE, lw=2, label='CRDS 0024 (mean)')
a.set_xlabel('recorded charge (kDN)')
a.set_ylabel('recorded vs true charge (%)')
a.set_title('How far a pixel falls behind')
a.legend()
for name, f, col in (('curve from the lamp', L, BLUE), ('CRDS 0024 (mean)', L24, ORANGE)):
    g = np.gradient(f(xs), xs)
    b.plot(xs/1e3, 100*(1/g - 1), color=col, lw=2, label=name)
b.axvspan(3, 12, color='#f0efec', zorder=0)
b.text(3.4, b.get_ylim()[0], '', color=INK2)
b.set_xlabel('recorded charge (kDN)')
b.set_ylabel('local response vs low-charge limit (%)')
b.set_title('Local response (shaded: core charge at 2.8–4 µm)')
b.legend(loc='lower left')
fig.tight_layout()
fig.savefig(FIG/'fig_s_curves.png', dpi=140)
plt.close(fig)
print('recorded vs true at 5,10,20,40 kDN: lamp', [round(100*(x/L(x) - 1), 2) for x in (5e3, 1e4, 2e4, 4e4)], 'CRDS', [round(100*(x/L24(x) - 1), 2) for x in (5e3, 1e4, 2e4, 4e4)])

# 4. toy for the slope factor, then the real factors
tk = np.arange(1., 6.)
w = tk/(tk**2).sum()


def toy(a_, d=0.02, s=4e3):
    Cf = lambda rate: rate*tk*(1 + a_*rate*tk)
    out, in_ = Cf(s), Cf(s*(1 - d))
    measured = 1 - (w*in_).sum()/(w*out).sum()
    slope = s*(1 + 2*a_*s*tk)
    kap = (w*tk*slope).sum()/(w*out).sum()
    return measured, kap


print('toy, true depth 2%: a, measured, kappa, measured/kappa')
ca = np.linspace(-6e-7, 6e-7, 25)
ms_ = np.array([toy(x) for x in ca])
for x in (0., 3e-7, -3e-7):
    me, ka = toy(x)
    print(f'  a {x:.1e}: measured {100*me:.3f}%, factor {ka:.4f}, corrected {100*me/ka:.3f}%')
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
a.plot(ca*4e3*5*100, 100*ms_[:, 0], color=ORANGE, lw=2, label='depth you would measure')
a.plot(ca*4e3*5*100, 100*ms_[:, 0]/ms_[:, 1], color=BLUE, lw=2, label='after the slope factor')
a.axhline(2, color=INK2, lw=1)
a.text(-11.5, 2.003, 'true depth', color=INK2)
a.set_xlabel('ramp curvature left after correction (% at the last group)')
a.set_ylabel('transit depth (%)')
a.set_title('A simulated ramp: 2% transit')
a.legend(loc='upper left')
kp, kc = np.load(J/'lc_prism.npz'), np.load(J/'lc_crds.npz')
sm = lambda y: median_filter(y, 5, mode='nearest')
b.plot(kc['centres'], sm(kc['kappa_fit']), color=ORANGE, lw=2, label='with the CRDS curve')
b.plot(kp['centres'], sm(kp['kappa']), color=BLUE, lw=2, label='with the lamp curve')
b.axhline(1, color=INK2, lw=1)
b.set_xlabel('wavelength (µm)')
b.set_ylabel('slope factor')
b.set_title('The real factors, WASP-39 (running median of 5 bins)')
b.legend(loc='upper left')
fig.tight_layout()
fig.savefig(FIG/'fig_s_factor.png', dpi=140)
plt.close(fig)

# 5. per pixel against shared curve
core = np.array([med[max(int(q) - 1, 0), rs, c].max() for c, q in enumerate(n)])
f5reach = (m[-1] - m[0] + rate0)[10:21].copy()
reach = np.median(f5reach, axis=0)
d4 = np.load(B + 'flat4_pixels.npz')
r4 = np.median(d4['x2'][10:21], axis=0)
fig, ax = plt.subplots(2, 2, figsize=(11, 7.6))
a = ax[0, 0]
ci = np.arange(512)
sel_c = cols
a.plot(cols, core/1e3, color='#22211f', lw=2.2, label='star: brightest pixel used')
a.plot(ci, reach/1e3, color=BLUE, lw=1.8, label='slow lamp (FLAT5) reaches')
a.plot(ci, np.minimum(r4, 6e4)/1e3, color=TEAL, lw=1.8, label='fast lamp (FLAT4) reaches')
a.set_xlim(70, 260)
a.set_ylim(0, 78)
a.set_xlabel('detector column')
a.set_ylabel('charge (kDN)')
a.set_title('Where the lamps can calibrate a pixel')
a.legend(loc='upper right', fontsize=9)
e = np.load(B + 'lamp_own_curve.npy')


def fit_pixels(mm, cs, skip=3):
    rt = (mm[10] - mm[0])/10
    x = np.maximum(mm - mm[0] + rt, 0.)
    y = L(x)
    tt = np.arange(mm.shape[0], dtype=float)
    out = []
    for r_ in range(10, 21):
        for c_ in cs:
            if x[-1, r_, c_] < 8e3:
                out.append(np.nan)
                continue
            u = x[skip:, r_, c_]/SC
            co = np.linalg.lstsq(np.c_[np.ones(len(u)), tt[skip:], u**2*SC], y[skip:, r_, c_], rcond=None)[0]
            out.append(-co[2]*SC*(4e4/SC)**2/4e4*100)
    return np.array(out)


cs = np.arange(89, 122)
x1, x2 = fit_pixels(d['2024'].astype(float), cs), fit_pixels(d['2026'].astype(float), cs)
g = np.isfinite(x1) & np.isfinite(x2)
g &= (np.abs(x1) < 15) & (np.abs(x2) < 15)
a = ax[0, 1]
a.plot(x1[g], x2[g], '.', ms=4, color=ORANGE, alpha=0.7)
a.set_xlabel('2024 lamp: pixel departure at 40 kDN (%)')
a.set_ylabel('2026 lamp: same pixel (%)')
a.set_title(f'Extrapolated from the slow lamp: r = {np.corrcoef(x1[g], x2[g])[0, 1]:.2f}')
print('FLAT5 extrapolated r', np.corrcoef(x1[g], x2[g])[0, 1], 'sd', x1[g].std())
a = ax[1, 0]
ea, la = d4['a_early'][10:21, 105:121].ravel(), d4['a_late'][10:21, 105:121].ravel()
g2 = (ea != 0) & (la != 0)
u_ = (3.8e4/SC)**2*SC/3.8e4*100
a.plot(ea[g2]*u_, la[g2]*u_, '.', ms=4, color=TEAL, alpha=0.7)
a.set_xlabel('2022–23 lamps: pixel departure at 38 kDN (%)')
a.set_ylabel('2024–26 lamps: same pixel (%)')
a.set_title(f'Measured with the fast lamp: r = {np.corrcoef(ea[g2], la[g2])[0, 1]:.2f}')
print('FLAT4 r', np.corrcoef(ea[g2], la[g2])[0, 1], 'sd', (ea[g2]*u_).std(), 'n', g2.sum())
a = ax[1, 1]
labs = ['no factor,\nshared curve', 'per-pixel\nslow lamp\n+ factor', 'shared curve\n+ factor', 'fast lamp on\n105–121\n+ factor']
vals = [177, 154, 121, 117]
cl = ['#b9b7b0', ORANGE, BLUE, TEAL]
a.bar(labs, vals, color=cl, width=0.62)
a.axhline(65, color=INK2, lw=1.2, ls='--')
for i_, v in enumerate(vals):
    a.text(i_, v + 3, str(v), ha='center', color=INK2)
a.set_ylabel('scatter against SOSS per column (ppm)')
a.set_ylim(0, 205)
a.tick_params(axis='x', labelsize=9)
a.set_title('What reduces the scatter (dashed: noise)')
fig.tight_layout()
fig.savefig(FIG/'fig_s_pixel.png', dpi=140)
plt.close(fig)
