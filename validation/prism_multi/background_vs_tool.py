"""The blank sky of CAL 4464 and 6635 against the JWST background tool for the same pointing and day, and how
well two measured curves describe a third visit.
python prism_multi/background_vs_tool.py  ->  runs/prism_multi/background/sky_vs_tool.png
Inputs in runs/prism_multi/background/: sky_sub512.npz (background_look.py), prism_calibration.npz and
jwst_background_tool.npz (background_tool_inputs.py). The tool's sky goes through the response and the slit's
image (16 columns wide: each column mixes wavelengths) before it is compared."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import nnls

OUT = 'runs/prism_multi/background'
z, c, t = (np.load(f'{OUT}/{f}.npz') for f in ('sky_sub512', 'prism_calibration', 'jwst_background_tool'))
names, sky, W = [str(n) for n in z['names']], z['sky'], c['wave']
KEYS = {'2024-07-07': ('4464e', '#2a78d6'), '2024-11-25': ('6635e', '#d95926'), '2024-08-18': ('6635l', '#1b8a5a')}
BANDS = ((.7, 1), (1, 1.5), (1.5, 2), (2, 2.5), (2.5, 3), (3, 3.5), (3.5, 4), (4, 4.5), (4.5, 5), (5, 5.25))
PARTS = {'zodi_bg': 'zodiacal', 'stray_light_bg': 'stray light', 'thermal_bg': 'thermal', 'nonzodi_bg': 'Galaxy'}
SLIT = np.r_[.5, np.ones(15), .5]/16
lit = np.where(np.isfinite(W))[0]
response = np.zeros(512)
response[lit] = np.nan_to_num(np.nanmedian(c['flat'][9:21][:, lit], 0))*c['pixel_sr']     # DN/s per MJy/sr
g = np.where((W > .7) & (W < 5.25))[0]


def through(key, part):
    v = np.nan_to_num(np.interp(W, t['wave'], t[f'{key}_{part}']))
    return np.convolve(v*response, SLIT, 'same')


unit = np.convolve(response, SLIT, 'same')
data = {}
fig, ax = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey='row', constrained_layout=True,
                       gridspec_kw=dict(height_ratios=[2, 1]))
for a, (date, (key, color)) in zip(ax.T, KEYS.items()):
    n = next(i for i, v in enumerate(names) if date in v)
    s = np.full(512, np.nan)
    s[lit] = np.nanmedian(sky[n][9:21][:, lit], 0) - np.nanmedian(np.r_[sky[n][:5], sky[n][24:28]])
    total = through(key, 'total_bg')
    data[key] = s, total, through(key, 'thermal_bg')
    a[0].plot(W[g], (s/unit)[g], color=color, lw=1.8, label='measured')
    a[0].plot(W[g], (total/unit)[g], 'k-', lw=1.4, label='background tool, total')
    for (p, label), st in zip(PARTS.items(), ('--', ':', '-.', (0, (1, 3)))):
        a[0].plot(W[g], (through(key, p)/unit)[g], color='.45', ls=st, lw=1, label=label)
    a[0].set_yscale('log')
    a[0].set_ylim(4e-3, 3)
    a[0].set_title('CAL ' + names[n])
    a[1].plot(W[g], (s/total)[g], color=color, lw=1.4)
    a[1].axhline(1, color='k', lw=.8)
    a[1].set_ylim(.4, 1.3)
    a[1].set_xlabel('wavelength (um)')
    for b in a:
        b.grid(alpha=.25)
ax[0, 0].legend(frameon=False, fontsize=9, ncol=2, loc='upper left')
ax[0, 0].set_ylabel('sky (MJy/sr)')
ax[1, 0].set_ylabel('measured / tool')
fig.savefig(f'{OUT}/sky_vs_tool.png', dpi=120)


def bands(v):
    return ' '.join('%7.2f' % np.nanmedian(v[(W > a) & (W < b)]) for a, b in BANDS)


print('%-28s' % 'um' + ' '.join('%3.1f-%3.1f' % b for b in BANDS))
for k, (s, m, _) in data.items():
    print('%-28s' % f'measured / tool {k}' + bands(s/m))
for k, j in (('4464e', '6635l'), ('6635e', '6635l'), ('4464e', '6635e')):
    print('%-28s' % f'{k}/{j} measured' + bands(data[k][0]/data[j][0]))
    print('%-28s' % '            tool' + bands(data[k][1]/data[j][1]))


def fit(curves, s):
    q = np.isfinite(s[g]) & (s[g] > 0) & np.isfinite(curves[:, g]).all(0)
    A = curves[:, g[q]].T/s[g[q], None]
    v = np.linalg.lstsq(A, np.ones(q.sum()), rcond=None)[0]
    r = np.full(512, np.nan)
    r[g[q]] = A@v - 1
    return v, r


print('\nleftover after fitting the amplitudes, rms (%), and median per band (%)')
for k, (s, m, h) in data.items():
    q = g[np.isfinite(s[g]) & (s[g] > 0)]
    v = nnls(np.stack([m - h, h], 1)[q]/s[q, None], np.ones(len(q)))[0]
    r = np.full(512, np.nan)
    r[q] = (v[0]*(m - h) + v[1]*h)[q]/s[q] - 1
    others = [data[j][0] for j in data if j != k]
    rows = [(f'tool, {v[0]:.2f} sky + {v[1]:.2f} thermal', r)]
    rows += [('one curve, ' + j, fit(data[j][0][None], s)[1]) for j in data if j != k]
    v, r = fit(np.array(others), s)
    rows += [('both other visits %+.2f %+.2f' % tuple(v), r)]
    for label, r in rows:
        print(f'{k} {label:36s} {100*np.nanstd(r):5.1f} ' + bands(100*r))
