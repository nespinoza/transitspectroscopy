"""The blank sky of CAL 4464 and 6635 in SUB512: the extracted spectrum of the sky (sum over the rows of the
time-series aperture, 10 each side of the trace), normalised to its maximum and in DN/s, above the image of each visit, on the same columns.
python prism_multi/background_figure.py  (after background_look.py)  ->  runs/prism_multi/background/sky_2d_spectra.png"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm

OUT = 'runs/prism_multi/background'
z = np.load(f'{OUT}/sky_sub512.npz')
sky, names, x, wave, trace = z['sky'], [str(n) for n in z['names']], z['x'], z['wave'], z['trace']
nr, nc = sky.shape[1:]
rows = np.arange(nr)
center = np.median(trace)
box = np.abs(rows - center) <= 10
blank = [i for i, n in enumerate(names) if '2024-03-27' not in n]
other = [i for i in range(len(names)) if i not in blank]


def extract(image):
    """Sum over the aperture; a missing pixel takes the median of its row over 11 columns."""
    filled = image.copy()
    for r, c in np.argwhere(~np.isfinite(image)):
        filled[r, c] = np.nanmedian(image[r, max(c-5, 0):c+6])
    return filled[box].sum(0)


spectra = np.array([extract(s) for s in sky])
np.savez(f'{OUT}/sky_spectra.npz', spectra=spectra, names=names, x=x, wave=wave)
colors = dict(zip(blank, ('#2a78d6', '#d95926', '#1b8a5a')))
n = len(names)
fig, ax = plt.subplots(n + 2, 2, figsize=(13, 17), sharex='col', constrained_layout=True,
                       gridspec_kw=dict(height_ratios=[2.6, 2.6] + [1]*n, width_ratios=[60, 1]))
for i in blank:
    peak = spectra[i].max()
    ax[0, 0].plot(np.arange(nc), spectra[i]/peak, color=colors[i], lw=1.6, label=f'CAL {names[i]} (/ {peak:.1f} DN/s)')
    ax[1, 0].plot(np.arange(nc), spectra[i], color=colors[i], lw=1.6, label='CAL ' + names[i])
ax[0, 0].set_ylabel('sky / its maximum')
ax[1, 0].set_ylabel('sky in the aperture (DN/s per column)')
ax[0, 0].set_title('Extracted spectrum of the sky, sum of 21 rows (about 15 of them lit)', pad=26)
for a in ax[:2]:
    a[0].axhline(0, color='.5', lw=.7)
    a[0].legend(frameon=False)
    a[0].grid(alpha=.25)
    a[1].axis('off')
order = np.argsort(wave)
top = ax[0, 0].secondary_xaxis('top')
ticks = np.array([.7, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5])
top.set_xticks(np.interp(ticks, wave[order], x[order]), [f'{t:g}' for t in ticks])
top.set_xlabel('wavelength (um)')
for a, i in zip(ax[2:], blank + other):
    vmax = 6 if i in blank else np.nanpercentile(sky[i], 99)
    im = a[0].imshow(sky[i], origin='lower', aspect='auto', cmap='viridis', interpolation='nearest',
                     norm=PowerNorm(.5, 0, vmax))
    for edge in (center - 10.5, center + 10.5):
        a[0].axhline(edge, color='w', ls='--', lw=.8)
    a[0].set_ylabel('row')
    a[0].set_title('CAL ' + names[i] + ('' if i in blank else ': a source in the slit, not blank sky (own scale)'), fontsize=10)
    fig.colorbar(im, cax=a[1], label='DN/s')
ax[-1, 0].set_xlabel('column of SUB512 (dashed lines: the aperture)')
ax[0, 0].set_xlim(-.5, nc - .5)
fig.savefig(f'{OUT}/sky_2d_spectra.png', dpi=130)
for i in blank + other:
    s = spectra[i]
    b = np.argmax(np.where(np.arange(nc) < 250, s, 0)); r = 250 + np.argmax(s[250:])
    lo = 150 + np.argmin(np.convolve(s, np.ones(9)/9, 'same')[150:400])
    w = lambda c: np.interp(c, x, wave)
    print(names[i], f'blue peak {s[b]:.1f} at {w(b):.2f} um; minimum {s[lo]:.1f} at {w(lo):.2f}; red peak {s[r]:.1f} at {w(r):.2f}')
print('sky / its maximum')
for lo, hi in ((.7, .9), (1.5, 2), (2, 2.5), (2.5, 3.5), (3.5, 4), (4, 4.5), (4.5, 5), (5, 5.3)):
    c = x[(wave > lo) & (wave < hi)]
    print(f'{lo}-{hi} um ', *('%.3f' % np.median(spectra[i][c]/spectra[i].max()) for i in blank))
