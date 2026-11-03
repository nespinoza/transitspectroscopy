"""Observed against linear counts with a detector fit on top: for the brightest pixel per column of
the fit window (padding columns at its edges left out), every group of every dataset; left, data
(points) and model (lines) against the linear counts lambda t of the fitted light; right,
data - model per dataset.
  python prism_share_count_fit.py <ramps dir> <fit or checkpoint npz> <first col> <last col + 1>
      <out png> [ROOM0] [fixed Q_on; -] [reduced] [panels]
  (reduced: a prism_share_reduced.py fit; panels: one panel per dataset, residuals below each)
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


def main():
    directory, fit_npz, c_start, c_end, out = sys.argv[1:6]
    panels = sys.argv[-1] == 'panels'
    if panels:
        sys.argv.pop()
    reduced = sys.argv[-1] == 'reduced'
    if reduced:
        sys.argv.pop()
    if len(sys.argv) > 6:
        M.ROOM0 = float(sys.argv[6])
    if len(sys.argv) > 7 and sys.argv[7] != '-':
        M.Q_ON_FIX = float(sys.argv[7])
    P = M.prepare(directory, (int(c_start), int(c_end)))
    if reduced:
        import prism_share_reduced as R
        prob = R.ReducedProblem(P, M.DATASETS)
    else:
        prob = M.Problem(P, M.DATASETS)
    v = prob.unpack(jnp.asarray(np.load(fit_npz)['theta']))
    b, g, full, knee, bloom = prob.physical(v)
    if panels:
        n_cols = 4
        n_rows = -(-len(M.DATASETS)//n_cols)
        fig = plt.figure(figsize=(4.2*n_cols, 4.6*n_rows))
        grid = fig.add_gridspec(2*n_rows, n_cols, height_ratios=[2.2, 1]*n_rows, hspace=0.08,
                                wspace=0.28)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for k, t in enumerate(M.DATASETS):
        i = M.DATASETS.index(t)
        xd = np.asarray(P['states'][t]['x'], float)
        n = xd.shape[0]
        lam = np.asarray(prob.lam(v, t))
        xm = np.asarray(M.simulate(prob.lam(v, t), b, g, full, knee, bloom, n, prob.n_sub[t],
                                   v['tau'][i]))
        xm = xm + np.asarray(prob.put(jnp.zeros(prob.shape), 60.*v[f'e_bias_{t}']))[None]
        fitted = np.zeros(prob.shape, bool).ravel()
        fitted[prob.idx] = True
        j = np.nonzero(fitted.reshape(prob.shape).any(0)[1:-1])[0] + 1   # no edge columns
        r_best = np.argmax(lam, 0)[j]
        grp = np.arange(1, n + 1, dtype=float)[:, None] + float(v['tau'][i])
        linear = lam[r_best, j][None]*grp
        obs, mod = xd[:, r_best, j], xm[:, r_best, j]
        color = f'C{k % 10}'
        marker = 'o' if k < 10 else 's'
        order = np.argsort(linear, 0)
        rms = float(np.sqrt(np.mean((obs - mod)**2)))
        if panels:
            top = fig.add_subplot(grid[2*(k // n_cols), k % n_cols])
            bottom = fig.add_subplot(grid[2*(k // n_cols) + 1, k % n_cols], sharex=top)
            top.plot([0, 1.5e5], [0, 1.5e5], 'k:', lw=0.7)
            top.scatter(linear.ravel(), obs.ravel(), s=9, color='C0', zorder=3, label='data')
            for c in range(len(j)):
                top.plot(linear[order[:, c], c], mod[order[:, c], c], '-', color='C3', lw=0.8,
                         alpha=0.8, label='model' if c == 0 else None)
            top.set_ylim(0, 6.2e4)
            top.set_xlim(0, 1.05*linear.max())
            top.set_title(f'{t}: {n} groups, rms {rms:.0f} DN', fontsize=9)
            top.tick_params(labelbottom=False, labelsize=7)
            top.grid(alpha=0.3)
            if k % n_cols == 0:
                top.set_ylabel('observed counts (DN)', fontsize=8)
            if k == 0:
                top.legend(fontsize=7, loc='lower right')
            bottom.axhline(0, color='k', lw=0.5)
            bottom.scatter(linear.ravel(), (obs - mod).ravel(), s=7, color='C0')
            lim = max(50., 1.1*np.abs(obs - mod).max())
            bottom.set_ylim(-lim, lim)
            bottom.tick_params(labelsize=7)
            bottom.grid(alpha=0.3)
            bottom.set_xlabel('linear counts (DN)', fontsize=8)
            if k % n_cols == 0:
                bottom.set_ylabel('data - model', fontsize=8)
            print(t, 'rms data - model (DN)', round(rms, 1), flush=True)
            continue
        axes[0].scatter(linear.ravel(), obs.ravel(), s=6, color=color, marker=marker, alpha=0.6,
                        label=f'{t} ({n} groups)')
        for c in range(len(j)):
            axes[0].plot(linear[order[:, c], c], mod[order[:, c], c], '-', color=color, lw=0.7,
                         alpha=0.8)
        axes[1].scatter(linear.ravel(), (obs - mod).ravel(), s=6, color=color, marker=marker,
                        alpha=0.7)
        print(t, 'rms data - model (DN)', round(float(np.sqrt(np.mean((obs - mod)**2))), 1),
              flush=True)
    if panels:
        fig.suptitle(f'brightest pixel per column, columns {c_start}-{int(c_end) - 1}: data '
                     '(points) and model (lines); dotted: linear', fontsize=11, y=0.995)
        fig.savefig(out, dpi=110, bbox_inches='tight')
        print('saved', out)
        return
    m = np.linspace(0, 1.5e5, 10)
    axes[0].plot(m, m, 'k:', lw=0.8)
    axes[0].set_xlim(0, 1.5e5)
    axes[0].set_ylim(0, 6.2e4)
    axes[0].set_xlabel('linear counts lambda t (DN, fitted lambda)')
    axes[0].set_ylabel('observed counts (DN)')
    axes[0].set_title(f'brightest pixel per column, columns {c_start}-{int(c_end) - 1}: '
                      'points data, lines model', fontsize=10)
    axes[0].legend(fontsize=7, ncol=2, loc='lower right', markerscale=2)
    axes[1].axhline(0, color='k', lw=0.5)
    axes[1].set_xlim(0, 1.5e5)
    axes[1].set_yscale('symlog', linthresh=100)
    axes[1].set_xlabel('linear counts lambda t (DN, fitted lambda)')
    axes[1].set_ylabel('data - model (DN)')
    axes[1].set_title('residuals (linear within +-100 DN, log beyond)', fontsize=10)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print('saved', out)


if __name__ == '__main__':
    main()
