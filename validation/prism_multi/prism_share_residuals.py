"""Where a detector fit (prism_share_model.py) misses the ramps: per dataset, a map of chi2/obs
per pixel, and the data - model increments (DN) against group for rows 12-17 of one column.
With an option-B npz (prism_share_depth_column.py), WASP-39 b in transit is added.
  python prism_share_residuals.py <ramps dir> <fit npz> <first col> <last col + 1> <out png>
      [ROOM0 (0.01)] [fixed Q_on; -] [option-B npz; -] [column (106)]
Prints chi2/obs per row and dataset (rows 12-17), to compare fits.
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

ROWS_SHOWN = (12, 13, 14, 15, 16, 17)


def main():
    directory, fit_npz, c_start, c_end, out = sys.argv[1:6]
    if len(sys.argv) > 6:
        M.ROOM0 = float(sys.argv[6])
    if len(sys.argv) > 7 and sys.argv[7] != '-':
        M.Q_ON_FIX = float(sys.argv[7])
    depth_npz = sys.argv[8] if len(sys.argv) > 8 and sys.argv[8] != '-' else None
    column = int(sys.argv[9]) if len(sys.argv) > 9 else 106
    P = M.prepare(directory, (int(c_start), int(c_end)))
    prob = M.Problem(P, M.DATASETS)
    v = prob.unpack(jnp.asarray(np.load(fit_npz)['theta']))
    b, g, full, knee, bloom = prob.physical(v)
    r0, c0 = P['r0'], P['c0']
    cases = [(t, prob.lam(v, t), v['tau'][i], v[f'e_bias_{t}'], t)
             for i, t in enumerate(M.DATASETS)]
    if depth_npz:
        d = np.load(depth_npz)
        n = prob.n
        cases.append(('wasp39 in transit', jnp.asarray(d['lam_in']), d['theta'][0],
                      jnp.asarray(d['theta'][-n:]), 'wasp39_in'))
    fig, axes = plt.subplots(2, len(cases), figsize=(3.2*len(cases), 6.5))
    print('chi2/obs per row', ROWS_SHOWN, '(region columns) and total:')
    for k, (name, lam, tau, e_bias, key) in enumerate(cases):
        x_data = P['states'][key]['x']
        n_groups = x_data.shape[0]
        x = np.asarray(M.simulate(lam, b, g, full, knee, bloom, n_groups,
                                  prob.n_sub[key if key != 'wasp39_in' else 'wasp39'], tau))
        bias = np.asarray(prob.put(jnp.zeros(prob.shape), 60.*e_bias))
        inc_d = np.diff(np.concatenate([np.zeros((1,) + prob.shape), x_data]), axis=0)
        inc_m = np.diff(np.concatenate([np.zeros((1,) + prob.shape), x]), axis=0)
        inc_m[0] += bias
        white = P['white'][key].reshape(-1, *P['white'][key].shape[2:])[prob.idx]
        res = (inc_d - inc_m).reshape(n_groups, -1)[:, prob.idx]
        wres = np.einsum('pkl,lp->kp', white, res)
        chi = np.full(prob.shape, np.nan)
        chi.ravel()[prob.idx] = (wres**2).mean(0)
        ax = axes[0, k]
        im = ax.imshow(np.log10(chi), origin='lower', vmin=0, vmax=4, cmap='magma',
                       extent=(c0 - 0.5, c0 + prob.shape[1] - 0.5, r0 - 0.5,
                               r0 + prob.shape[0] - 0.5))
        ax.set_title(f'{name}\nchi2/obs {np.nanmean(chi):.0f}', fontsize=9)
        ax.set_xlabel('column')
        if k == 0:
            ax.set_ylabel('row')
        ax = axes[1, k]
        j = column - c0
        for row in ROWS_SHOWN:
            i = row - r0
            if P['use'][i, j]:
                ax.plot(np.arange(1, n_groups + 1), inc_d[:, i, j] - inc_m[:, i, j], '.-',
                        label=f'row {row}')
        ax.axhline(0, color='k', lw=0.5)
        ax.set_xlabel('group')
        if k == 0:
            ax.set_ylabel(f'data - model increment (DN), column {column}')
        ax.grid(alpha=0.3)
        per_row = [np.nanmean(chi[r - r0, 1:-1]) for r in ROWS_SHOWN]
        print(f'  {name:18s}', ' '.join(f'{c:7.0f}' for c in per_row),
              f'  total {np.nanmean(chi):.0f}', flush=True)
    axes[1, 0].legend(fontsize=7)
    fig.colorbar(im, ax=axes[0].tolist(), label='log10 chi2/obs', shrink=0.8)
    fig.savefig(out, dpi=110, bbox_inches='tight')
    print('saved', out)


if __name__ == '__main__':
    main()
