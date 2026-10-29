"""Maps of the per-pixel non-linearity and exchange coefficients, and the exchange against
charge (from wasp39_exchange_maps.py).
  python wasp39_exchange_figure.py <prefix of wasp39_exchange_maps.py> <model> <out stem>
writes <out stem>_maps.png and <out stem>_charge.png.
"""
import sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

prefix, model, stem = sys.argv[1:4]
arrays = np.load(prefix + '.npz')
info = json.load(open(prefix + '.json'))[model]
tag = model.replace(' ', '_').replace(',', '').replace('(', '').replace(')', '')
get = lambda state, key: arrays[f'{tag}|{state}|{key}']
ROW0, COL0 = 9, 40
rows = slice(1, 12)                                  # subarray rows 10-20
kept, charge = arrays['kept'][rows], arrays['charge_last'][rows]
extent = (COL0 - 0.5, COL0 + kept.shape[1] - 0.5, 20.5, 9.5)
sigma = info['spec']['sigma']


def masked(m):
    return np.where(np.isfinite(m), m, np.nan)


panels = [('groups kept', kept, 'viridis', (1.5, 5.5)),
          ('log10 charge at last group kept (DN)', np.log10(np.maximum(charge, 1)), 'magma',
           (1, 4.8)),
          ('self c1 = g\'(0) (scale degenerate with lambda: relative only)',
           get('out', 'c1')[rows], 'coolwarm',
           tuple(np.nanpercentile(get('out', 'c1')[rows][charge > 2000], [2, 98]))),
          ('CRDS c1', arrays['crds_c1'][rows], 'coolwarm', (0.9, 1.1)),
          ('self c2/c1 x 1e4 (fraction at 10 kDN)', 1e4*get('out', 'c2_over_c1')[rows],
           'coolwarm', (-0.1, 0.1)),
          ('CRDS c2/c1 x 1e4', 1e4*arrays['crds_c2_over_c1'][rows], 'coolwarm', (-0.1, 0.1))]
if sigma:
    for o, label in (('h', 'row neighbours'), ('v', 'column neighbours'),
                     ('d', 'diagonal neighbours')):
        d = get('out', f'delta_{o}')[rows]
        e = get('out', f'delta_{o}_error')[rows]
        panels.append((f'delta {o} ({label})', d, 'PuOr', (-2*sigma, 2*sigma)))
        panels.append((f'delta {o}: error / prior sigma (1: prior only)', e/sigma, 'Greys_r',
                       (0, 1)))
    panels.append(('delta d: segment 1 - segment 4', get('seg1', 'delta_d')[rows]
                   - get('seg4', 'delta_d')[rows], 'PuOr', (-2*sigma, 2*sigma)))
fig, axes = plt.subplots(len(panels), 1, figsize=(12, 1.35*len(panels) + 0.6), sharex=True)
for ax, (title, image, cmap, (vmin, vmax)) in zip(axes, panels):
    cm = matplotlib.colormaps[cmap].copy()
    cm.set_bad('0.85')
    im = ax.imshow(masked(image), extent=extent, aspect='auto', cmap=cm, vmin=vmin, vmax=vmax,
                   interpolation='nearest')
    ax.set_title(title, fontsize=9, loc='left')
    ax.set_ylabel('row')
    fig.colorbar(im, ax=ax, pad=0.01, fraction=0.03)
axes[-1].set_xlabel('column (SUB512)')
fig.suptitle(model, fontsize=10)
fig.tight_layout()
fig.savefig(stem + '_maps.png', dpi=130)

# Exchange against charge: f_o(c) and kappa per pixel = f_o(c_p) + delta_p.
shared = info['shared_out']
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
c = np.linspace(0, max(charge.max()/1e4, 0.1), 200)
row_index = np.broadcast_to(np.arange(10, 21)[:, None], charge.shape)
for i, o in enumerate(('h', 'v', 'd')):
    ax = axes[i]
    beta = [shared[f'beta {o} c^{n}'][0] for n in range(3) if f'beta {o} c^{n}' in shared]
    f = lambda x: sum((b*x**n for n, b in enumerate(beta)), np.zeros_like(x))
    if sigma:
        d, e = get('out', f'delta_{o}')[rows], get('out', f'delta_{o}_error')[rows]
        good = (e < 0.7*sigma) & (kept > 0)
        sc = ax.scatter(charge[good]/1e4, f(charge[good]/1e4) + d[good], c=row_index[good],
                        s=6, cmap='tab20', vmin=9.5, vmax=21.5)
    ax.plot(c, f(c), 'k-', label='f(c), pair charge')
    ax.set_xlabel('charge at last group kept / 1e4 DN')
    ax.set_title(f'kappa {o}', fontsize=10)
    ax.axhline(0, color='0.6', lw=0.5)
    ax.legend(fontsize=8)
axes[0].set_ylabel('kappa (pixel: f(c_p) + delta_p)')
if sigma:
    fig.colorbar(sc, ax=axes[2], label='row')
ax = axes[3]
ok = np.isfinite(get('out', 'c2_over_c1')[rows]) & (charge > 300)
sc = ax.scatter(charge[ok]/1e4, 1e4*get('out', 'c2_over_c1')[rows][ok], c=row_index[ok], s=6,
                cmap='tab20', vmin=9.5, vmax=21.5, label='self')
ax.scatter(charge[ok]/1e4, 1e4*arrays['crds_c2_over_c1'][rows][ok], c='0.6', s=3,
           label='CRDS')
ax.set_ylim(-0.3, 0.3)
ax.set_xlabel('charge at last group kept / 1e4 DN')
ax.set_title('c2/c1 x 1e4', fontsize=10)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(stem + '_charge.png', dpi=130)
