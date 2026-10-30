"""Figures of the sharing model fit (prism_share_model.py on a column window) for the write-up:
model and data ramps of rows 13-16 at one column in four datasets, and the per-pixel WASP-39 b
depths 1 - lambda_in/lambda_out.
  python prism_share_figure.py <ramps dir> <fit npz> <first column> <last column + 1> <out dir>
"""
import sys
from pathlib import Path
import numpy as np
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M  # noqa: E402

directory, fit_npz, c_start, c_end, out = sys.argv[1:6]
out = Path(out)
P = M.prepare(directory, (int(c_start), int(c_end)))
fit = np.load(fit_npz)
prob = M.Problem(P, M.DATASETS)
v = prob.unpack(jnp.asarray(fit['theta']))
b, g, full, width, bloom = prob.physical(v)
r0, c0 = P['r0'], P['c0']

# 1. ramps
column = 106
j = column - c0
shown = ('kepler51', 'ph2a', 'wasp39', 'hats72')
fig, axes = plt.subplots(4, 4, figsize=(12, 10), sharex='col')
for col, t in enumerate(shown):
    n_groups = P['states'][t]['x'].shape[0]
    i_t = M.DATASETS.index(t)
    x = np.asarray(M.simulate(prob.lam(v, t), b, g, full, width, bloom, n_groups,
                              prob.n_sub[t], v['tau'][i_t]))
    bias = np.asarray(prob.put(jnp.zeros(prob.shape), 60.*v[f'e_bias_{t}']))
    lam = np.asarray(prob.lam(v, t))
    times = np.arange(1, n_groups + 1) + np.r_[float(v['tau'][i_t]), np.zeros(n_groups - 1)]
    for row_i, row in enumerate((13, 14, 15, 16)):
        i = row - r0
        ax = axes[row_i, col]
        ax.plot(times, P['states'][t]['x'][:, i, j]/1e3, 'ko', ms=4, label='data')
        ax.plot(times, (x[:, i, j] + bias[i, j])/1e3, 'C0-', label='model')
        ax.plot(times, lam[i, j]*times/1e3, ':', color='0.5', label='lambda t')
        ax.set_title(f'{t}, row {row}', fontsize=9)
        if col == 0:
            ax.set_ylabel('kDN')
        if row_i == 3:
            ax.set_xlabel('time since reset (groups)')
        ax.grid(alpha=0.3)
axes[0, 0].legend(fontsize=7)
fig.suptitle(f'Sharing + spill model fitted out of transit, column {column}', fontsize=10)
fig.tight_layout()
fig.savefig(out/'fig_share_ramps.pdf')

# 2. per-pixel depths
lo, li = fit['lam_out'], fit['lam_in']
use = P['use']
x_w = P['states']['wasp39']['x']
rows = slice(10 - r0, 21 - r0)
depth = np.where(use, 1e3*(1 - li/lo), np.nan)[rows, 1:-1]
fig, ax = plt.subplots(figsize=(8, 4.8))
im = ax.imshow(depth, cmap='coolwarm', vmin=0, vmax=45, origin='upper', aspect='auto',
               extent=(c0 + 0.5, c0 + depth.shape[1] + 0.5, 20.5, 9.5))
for i in range(depth.shape[0]):
    for jj in range(depth.shape[1]):
        if np.isfinite(depth[i, jj]):
            star = '*' if x_w[-1, 10 - r0 + i, jj + 1] > 45e3 else ''
            ax.text(c0 + 1 + jj, 10 + i, f'{depth[i, jj]:.0f}{star}', ha='center',
                    va='center', fontsize=6.5)
fig.colorbar(im, ax=ax, label='1 - lambda_in/lambda_out (thousand ppm)')
ax.set_xlabel('column')
ax.set_ylabel('row')
ax.set_title('WASP-39 b per-pixel depths, detector fixed (* = full in WASP-39 b; blank = not '
             'fitted)', fontsize=9)
fig.tight_layout()
fig.savefig(out/'fig_share_depthmap.pdf')
print('saved', out, flush=True)
