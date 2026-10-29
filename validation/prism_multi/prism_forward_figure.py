"""Figures of the forward model at its MAP (prism_forward_model.py on a column window) for the
model write-up: ramps and charge of three pixels in three datasets, the model's ingredients
(read-out, collection near full well, blooming shares, exchange), and the depths per bin.
  python prism_forward_figure.py <ramps dir> <map npz> <map json> <first column>
      <last column + 1> <out dir>
"""
import sys, json
from pathlib import Path
import numpy as np
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_forward_model as F  # noqa: E402

directory, map_npz, map_json, c_start, c_end, out = sys.argv[1:7]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
P = F.prepare(directory, (int(c_start), int(c_end)))
v = dict(np.load(map_npz))
summary = json.load(open(map_json))['map']
use = P['use']
idx = np.nonzero(use.ravel())[0]
shape = P['shape']
r0, c0 = P['r0'], P['c0']


def put(base, values):
    m = np.array(base, float).ravel()
    m[idx] = values
    return m.reshape(shape)


a1 = put(P['a1'], P['a1'].ravel()[idx] + F.SIGMA_A*v['e_a1'])
a2 = put(P['a2'], P['a2'].ravel()[idx] + F.SIGMA_A*v['e_a2'])
a3 = put(np.zeros(shape), F.SIGMA_A*v['e_a3'])
full = put(P['full'], P['full'].ravel()[idx] + 3000.*v['e_full'])
width, kappa, tau = float(v['width']), np.asarray(v['kappa']), np.asarray(v['tau'])
c = float(v['eta'])*np.asarray(v['share'])
lam = {}
for t in F.RATES:
    scale = np.maximum(0.01*np.abs(P['lam'][t]), 2.0).ravel()[idx]
    lam[t] = put(P['lam'][t], P['lam'][t].ravel()[idx] + scale*v[f'e_lam_{t}'])
n_sub = {t: int(np.clip(np.ceil(np.percentile(P['lam'][t][use], 99.5)/F.STEP_DN), 2, 20))
         for t in F.RATES}

# 1. ramps and charge of rows 14-16 at one column, three datasets
column = 106
j = column - c0
fig, axes = plt.subplots(3, 3, figsize=(11, 8.5), sharex='col')
for col, t in enumerate(('kepler51', 'ph2', 'wasp39_out')):
    n_groups = P['ramps'][t].shape[0]
    x, q = F.simulate(jnp.asarray(lam[t]), a1, a2, a3, jnp.asarray(full), width,
                      jnp.asarray(kappa), jnp.asarray(c), n_groups, n_sub[t],
                      float(tau[F.RATES.index(t)]), charge=True)
    x, q = np.asarray(x), np.asarray(q)
    times = np.arange(1, n_groups + 1) + np.r_[tau[F.RATES.index(t)], np.zeros(n_groups - 1)]
    bias = put(np.zeros(shape), 60.*v[f'e_bias_{t}'])
    for row_i, row in enumerate((14, 15, 16)):
        i = row - r0
        ax = axes[row_i, col]
        ax.plot(times, P['ramps'][t][:, i, j]/1e3, 'ko', ms=4, label='data (recorded)')
        ax.plot(times, (x[:, i, j] + bias[i, j])/1e3, 'C0-', label='model: recorded R(Q) + b')
        ax.plot(times, q[:, i, j]/1e3, 'C1--', label='model: collected charge Q')
        ax.plot(times, lam[t][i, j]*times/1e3, ':', color='0.5', label='linear: lambda t')
        ax.axhline(full[i, j]/1e3, color='C3', lw=0.6)
        ax.set_title(f'{t}, row {row}, column {column}', fontsize=9)
        if col == 0:
            ax.set_ylabel('kDN (charge in DN units)')
        if row_i == 2:
            ax.set_xlabel('time since reset (groups)')
        ax.grid(alpha=0.3)
axes[0, 0].legend(fontsize=7)
fig.suptitle('Forward model at the MAP (columns %s-%d): red line = full well F of the pixel'
             % (c_start, int(c_end) - 1), fontsize=10)
fig.tight_layout()
fig.savefig(out/'fig_ramps.pdf')

# 2. ingredients
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
Q = np.linspace(500, 7e4, 400)
for row, style in ((14, '-'), (15, '-'), (16, '--')):
    i = row - r0
    u = Q/F.U
    R = Q*(1 + a1[i, j]*u + a2[i, j]*u**2 + a3[i, j]*u**3)
    axes[0].plot(Q/1e3, R/np.maximum(Q, 1), style, label=f'row {row}, column {column}')
axes[0].set_xlabel('collected charge Q (kDN)')
axes[0].set_ylabel('R(Q) / Q (read-out gain)')
axes[0].legend(fontsize=7)
i = 15 - r0
s = np.clip(1 - (full[i, j] - Q)/width, 0, 1)
axes[1].plot(Q/1e3, 1 - s, 'C0')
axes[1].axvline(full[i, j]/1e3, color='C3', lw=0.6)
axes[1].set_xlabel('collected charge Q (kDN)')
axes[1].set_ylabel('own collection 1 - s(Q)')
axes[1].set_title(f'F = {full[i, j]:.0f}, W = {width:.0f} (row 15)', fontsize=9)
grid = np.zeros((2*F.SPILL_ROWS + 1, 2*F.SPILL_COLUMNS + 1))
for (dy, dx), value in zip(F.SPILL, c):
    grid[dy + F.SPILL_ROWS, dx + F.SPILL_COLUMNS] = value
im = axes[2].imshow(grid, cmap='viridis', origin='upper',
                    extent=(-1.5, 1.5, F.SPILL_ROWS + 0.5, -F.SPILL_ROWS - 0.5))
for (dy, dx), value in zip(F.SPILL, c):
    axes[2].text(dx, dy, f'{value:.2f}', ha='center', va='center', fontsize=7, color='w')
axes[2].text(0, 0, 'full\npixel', ha='center', va='center', fontsize=7, color='w')
axes[2].set_title(f'blooming shares c_off (eta = {c.sum():.2f})', fontsize=9)
axes[2].set_xlabel('column offset')
axes[2].set_ylabel('row offset')
fig.colorbar(im, ax=axes[2], fraction=0.05)
cc = np.linspace(0, 6, 100)
for o, name in enumerate(('horizontal', 'vertical', 'diagonal')):
    axes[3].plot(cc*1e4/1e3, kappa[o, 0] + kappa[o, 1]*cc, label=name)
axes[3].set_xlabel('mean charge of the pair (kDN)')
axes[3].set_ylabel('kappa_o(c)')
axes[3].set_title('exchange strength (MAP)', fontsize=9)
axes[3].legend(fontsize=7)
for ax in axes:
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(out/'fig_ingredients.pdf')

# 3. depths
table = summary['depths']['table']
fig, ax = plt.subplots(figsize=(6.5, 3.6))
b = np.array([r['bin'] for r in table]) + 0.02
for key, style, label in (('soss', 'ks', 'NIRISS SOSS'), ('cut', 'C0o', 'CRDS + group cut'),
                          ('model', 'C3D', 'forward model (MAP)')):
    ax.plot(b, [r[key] for r in table], style, label=label)
ax.set_xlabel('wavelength (um, bin centre)')
ax.set_ylabel('transit depth (ppm)')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(out/'fig_depths.pdf')
print('saved', out, flush=True)
