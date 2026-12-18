"""2-D image of WASP-103 (program 5022, the visit two rows off every other trace) next to TRAPPIST-1 1331 o001.
Rows: (a, b) level at the last group, kDN (raw - superbias - background-row median, median over blocks), full 32 x 512;
(c) the light per group (first group difference) cross-dispersion profile, summed over the bright columns; (d) trace
centre (light-weighted mean row, +-4 rows around the peak) vs column.
  python prism_multi/wasp103_image.py      (from validation/)
Output: prism_multi/doc/archive/wasp103_image.png
"""
import glob
import json

import matplotlib.pyplot as plt
import numpy as np

T = {'WASP-103 (5022 o001 e04103)': 'runs/prism_multi/archive/arch_wasp103_05022o001e04103_*-seg*.npz',
     'WASP-103 (5022 o001 e04104)': 'runs/prism_multi/archive/arch_wasp103_05022o001e04104_*-seg*.npz',
     'TRAPPIST-1 (1331 o001)': 'runs/prism_multi/full/full_trappist1_1331o001*-seg*.npz'}


def load(pat):
    fs = sorted(f for f in glob.glob(pat) if not f.endswith('.part.npz'))
    Ls = []
    for f in fs:
        z = np.load(f)
        R = z['blk'] - z['bgblk'][:, :, None]
        Ls.append(np.median(R, axis=0))
    L = np.median(Ls, axis=0)                                   # (ng, 32, 512)
    h = json.loads(str(z['header']))
    return L, h, None


imgs = {k: load(p) for k, p in T.items()}
fig = plt.figure(figsize=(13, 10.5))
gs = fig.add_gridspec(5, 2, height_ratios=[1, 1, 1, 1.3, 0.06], hspace=0.55, wspace=0.18)
vmax = max(L[-1].max() for L, _, _ in imgs.values())/1e3
for i, (k, (L, h, sat)) in enumerate(imgs.items()):
    ax = fig.add_subplot(gs[i, :])
    im = ax.imshow(L[-1]/1e3, origin='lower', aspect='auto', cmap='magma', vmin=0, vmax=vmax,
                   interpolation='nearest')
    full = np.diff(L, axis=0)
    filled = ((full < 0.5*np.maximum(full[:1], 1)) & (L[:-1] > 25e3)).any(0)
    yy, xx = np.nonzero(filled)
    ax.plot(xx, yy, 's', mfc='none', mec='cyan', ms=3.5, mew=0.6, label=f'full before last group ({filled.sum()})')
    for r in (14.8, 16.7):
        ax.axhline(r, color='w', lw=0.5, ls=':')
    ax.set_title(f'{k}: level at group {h["NGROUPS"]} (kDN), SUBSTRT1/2 {h.get("SUBSTRT1")}/{h.get("SUBSTRT2")}, '
                 f'peak {L[-1].max()/1e3:.1f} kDN', fontsize=10)
    ax.set_ylabel('row')
    ax.legend(loc='upper right', fontsize=8, framealpha=0.6)
cb = fig.colorbar(im, cax=fig.add_subplot(gs[4, :]), orientation='horizontal')
cb.set_label('level, kDN (dotted lines: rows 14.8 = usual trace centre, 16.7 = WASP-103)')

axp = fig.add_subplot(gs[3, 0])
axc = fig.add_subplot(gs[3, 1])
rows = np.arange(32)
for (k, (L, h, _)), c in zip(imgs.items(), ('C3', 'C1', 'C0')):
    F = L[1] - L[0]
    colsum = F[4:28].sum(0)
    bright = colsum > 0.3*colsum.max()
    prof = F[:, bright].sum(1)
    axp.semilogy(rows, np.maximum(prof/prof.max(), 1e-4), 'o-', ms=3, color=c, label=k)
    pk = np.argmax(F[4:28], axis=0) + 4
    cen = np.full(512, np.nan)
    for j in np.nonzero(bright)[0]:
        sl = slice(max(pk[j] - 4, 0), pk[j] + 5)
        w = np.maximum(F[sl, j], 0)
        cen[j] = (rows[sl]*w).sum()/w.sum()
    axc.plot(np.arange(512), cen, '.', ms=2, color=c, label=k)
axp.set_xlabel('row')
axp.set_ylabel('light per group, normalised')
axp.set_title('cross-dispersion profile (bright columns)', fontsize=10)
axp.legend(fontsize=8)
axp.set_ylim(1e-4, 1.5)
axc.set_xlabel('column')
axc.set_ylabel('trace centre (row)')
axc.set_title('trace centre vs column', fontsize=10)
axc.legend(fontsize=8, markerscale=4)
fig.savefig('prism_multi/doc/archive/wasp103_image.png', dpi=130, bbox_inches='tight')
print({k: (h['NGROUPS'], h['NINTS'], h.get('SUBARRAY'), h.get('SUBSTRT1'), h.get('SUBSTRT2'))
       for k, (L, h, _) in imgs.items()})
