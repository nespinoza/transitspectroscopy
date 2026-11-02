"""Data and model ramps of a detector fit (or its checkpoint) for chosen datasets: increments per
group of rows 12-18 at one column (points: data, lines: model), and chi2/obs per dataset.
  python prism_share_ramps.py <ramps dir> <fit or checkpoint npz> <first col> <last col + 1>
      <out png> <dataset,dataset,...> [ROOM0] [fixed Q_on; -] [column (106)]
Settings (refusal, halo, datasets, ghost order) from the PRISM_* environment, as for the fit.
"""
import sys
from pathlib import Path
import numpy as np
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M                                        # noqa: E402

ROWS_SHOWN = (12, 13, 14, 15, 16, 17, 18)


def main():
    directory, fit_npz, c_start, c_end, out, shown = sys.argv[1:7]
    if len(sys.argv) > 7:
        M.ROOM0 = float(sys.argv[7])
    if len(sys.argv) > 8 and sys.argv[8] != '-':
        M.Q_ON_FIX = float(sys.argv[8])
    column = int(sys.argv[9]) if len(sys.argv) > 9 else 106
    shown = shown.split(',')
    P = M.prepare(directory, (int(c_start), int(c_end)))
    prob = M.Problem(P, M.DATASETS)
    theta = jnp.asarray(np.load(fit_npz)['theta'])
    v = prob.unpack(theta)
    b, g, full, knee, bloom = prob.physical(v)
    parts = {k: np.asarray(x) for k, x in prob.residuals(theta, split=True).items()}
    print('chi2/obs', {t: round(float(parts[t] @ parts[t])/parts[t].size, 1)
                       for t in M.DATASETS}, flush=True)
    r0, j = P['r0'], column - P['c0']
    ncol = min(len(shown), 4)
    nrow = int(np.ceil(len(shown)/ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2*ncol, 3.6*nrow), squeeze=False)
    for k, t in enumerate(shown):
        ax = axes.flat[k]
        i = M.DATASETS.index(t)
        xd = P['states'][t]['x']
        n = xd.shape[0]
        x = np.asarray(M.simulate(prob.lam(v, t), b, g, full, knee, bloom, n, prob.n_sub[t],
                                  v['tau'][i]))
        zero = np.zeros((1,) + prob.shape)
        d = np.diff(np.r_[zero, xd], axis=0)
        m = np.diff(np.r_[zero, x], axis=0)
        m[0] += np.asarray(prob.put(jnp.zeros(prob.shape), 60.*v[f'e_bias_{t}']))
        grp = np.arange(1, n + 1)
        for c, row in enumerate(ROWS_SHOWN):
            ri = row - r0
            ax.plot(grp, d[:, ri, j], 'o', ms=4, color=f'C{c}')
            ax.plot(grp, m[:, ri, j], '-', color=f'C{c}', label=f'row {row}')
        ax.set_yscale('symlog', linthresh=100)
        chi = float(parts[t] @ parts[t])/parts[t].size
        ax.set_title(f'{t}: chi2/obs {chi:.0f}', fontsize=9)
        ax.set_xlabel('group')
        if k % ncol == 0:
            ax.set_ylabel(f'increment (DN), column {column}')
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=6)
    for ax in list(axes.flat)[len(shown):]:
        ax.axis('off')
    fig.suptitle('points: data, lines: model', fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print('saved', out)


if __name__ == '__main__':
    main()
