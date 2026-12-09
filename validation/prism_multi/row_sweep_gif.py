"""Animation of the row-pair sweep of the reset level at the start of a PRISM SUB512 exposure (WASP-39, raw file).

Per integration: group 1 minus its per-pixel median over integrations 120-320 (top), the same for group 2 minus
group 1 (middle: the offset is constant through the ramp, so it cancels there), and the median over the columns
of the top image, row by row (right).
  python prism_multi/row_sweep_gif.py   (from validation/)
Output: prism_multi/doc/pixel/row_sweep_wasp39.gif and a check frame row_sweep_wasp39_frame.png
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from matplotlib.animation import FuncAnimation, PillowWriter

F = 'data/wasp39_prism/jw01366004001_04101_00001-seg001_nrs1_uncal.fits'
with fits.open(F, memmap=True, do_not_scale_image_data=True) as h:
    bz = h['SCI'].header.get('BZERO', 0)
    X = np.asarray(h['SCI'].data[:320, :2], dtype=np.float32) + bz        # (320, 2, 32, 512)
    tg = h[0].header['TGROUP']*(h[0].header['NGROUPS'] + 1)
g1 = X[:, 0] - np.median(X[120:, 0], 0)
g21 = (X[:, 1] - X[:, 0]) - np.median(X[120:, 1] - X[120:, 0], 0)
prof = np.median(g1, axis=2)                                               # (ints, rows)
I0, I1, V = 28, 72, 350
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig = plt.figure(figsize=(11, 5.2), dpi=90)
gs = fig.add_gridspec(2, 2, width_ratios=[5, 1], hspace=0.35, wspace=0.08, left=0.07, right=0.97, top=0.86, bottom=0.11)
ax1, ax2, axp = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
kw = dict(origin='lower', aspect='auto', cmap='RdBu_r', vmin=-V, vmax=V, interpolation='nearest', extent=(-0.5, 511.5, -0.5, 31.5))
im1, im2 = ax1.imshow(g1[I0], **kw), ax2.imshow(g21[I0], **kw)
ax1.set_title('Group 1 minus its usual level (reset level and light)', loc='left', fontsize=10)
ax2.set_title('Group 2 minus group 1, minus its usual value (light only)', loc='left', fontsize=10)
ax2.set_xlabel('Column')
for a in (ax1, ax2):
    a.set_ylabel('Row')
cb = fig.colorbar(im1, ax=[ax1, ax2], location='left', pad=0.09, fraction=0.025)
cb.set_label('DN')
ln, = axp.plot(prof[I0], np.arange(32), color='#b2182b', lw=2)
axp.axvline(0, color='0.7', lw=0.8)
axp.axhspan(10.5, 19.5, color='0.92', zorder=0)
axp.text(V*1.45, 15, 'trace rows', rotation=270, va='center', ha='right', fontsize=8, color='0.4')
axp.set_xlim(-80, V*1.5)
axp.set_ylim(-0.5, 31.5)
axp.set_yticklabels([])
axp.set_xlabel('Median over columns (DN)')
axp.set_title('Group 1, per row', loc='left', fontsize=10)
sup = fig.suptitle('', x=0.07, ha='left', fontsize=12, fontweight='bold')


def draw(i):
    im1.set_data(g1[i])
    im2.set_data(g21[i])
    ln.set_xdata(prof[i])
    sup.set_text(f'WASP-39, NIRSpec PRISM SUB512: integration {i + 1}  ({i*tg:.0f} s after the start)')
    return im1, im2, ln, sup


draw(46)
fig.savefig('prism_multi/doc/pixel/row_sweep_wasp39_frame.png')
FuncAnimation(fig, draw, frames=range(I0, I1), blit=False).save('prism_multi/doc/pixel/row_sweep_wasp39.gif',
                                                               writer=PillowWriter(fps=4))
pk = prof.argmax(1)
print('integration: brightest row, its excess (DN)')
print(' '.join(f'{i + 1}:{pk[i]}/{prof[i].max():.0f}' for i in range(30, 70)))
