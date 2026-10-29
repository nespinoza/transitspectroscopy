"""Maps of the GP coefficient fields and residuals of wasp39_gp_charge_model.py.
  python wasp39_gp_charge_figure.py <npz of a pass> <title> <out.png>
"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

path, title, out_png = sys.argv[1:4]
a = np.load(path)
tag = 'GP_non-linearity_+_GP_charge_migration'
rows = slice(1, 12)                                  # subarray rows 10-20
extent = (39.5, 205.5, 20.5, 9.5)
top = float(a['TOP'])
a2, a3, a4 = (a[f'{tag}|a{j}'][rows] for j in (2, 3, 4))
c1 = 1 - 4*a2 + 9*a3 - 16*a4
c2 = (4*a2 - 24*a3 + 80*a4)/top
residual = a[f'{tag}|normalised_residuals'][:, rows]
panels = [('log10 charge, last group (DN)', np.log10(np.maximum(a['charge_last'][rows], 1)),
           'magma', None),
          ('a2 (GP over position)', a2, 'coolwarm', None),
          ('a3', a3, 'coolwarm', None), ('a4', a4, 'coolwarm', None),
          ('c2/c1 x 1e4 (fraction at 10 kDN)', 1e4*c2/c1, 'coolwarm', (-0.3, 0.3))]
for o in ('h', 'v', 'd'):
    for c in (0.5, 2., 5.):
        panels.append((f'kappa {o} at charge {c:g}e4 DN', a[f'{tag}|kappa {o} c={c}'][rows],
                       'PuOr', None))
panels.append(('rms normalised residual over groups (log10)',
               np.log10(np.sqrt(np.nanmean(residual**2, 0))), 'viridis', (-0.5, 2.5)))
fig, axes = plt.subplots(len(panels), 1, figsize=(12, 1.3*len(panels) + 0.6), sharex=True)
for ax, (label, image, cmap, limits) in zip(axes, panels):
    if limits is None:
        lo, hi = np.nanpercentile(image, [2, 98])
        if cmap in ('coolwarm', 'PuOr'):
            hi = max(abs(lo), abs(hi))
            lo = -hi
        limits = (lo, hi)
    im = ax.imshow(image, extent=extent, aspect='auto', cmap=cmap, vmin=limits[0],
                   vmax=limits[1], interpolation='nearest')
    ax.set_title(label, fontsize=9, loc='left')
    ax.set_ylabel('row')
    fig.colorbar(im, ax=ax, pad=0.01, fraction=0.03)
axes[-1].set_xlabel('column (SUB512)')
fig.suptitle(title, fontsize=10)
fig.tight_layout()
fig.savefig(out_png, dpi=120)
