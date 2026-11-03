"""How far does charge migrate from bright cores, and does a detector fit follow it? Per pixel
of the fit window: growth of the increments over the ramp (last / first increment, first
group excluded where possible: groups 2 and n) against the row offset from the column's core
(brightest row), data vs model, for chosen datasets. Pixels that saturate are left out.
  python prism_share_wing_growth.py <ramps dir> <fit npz> <first col> <last col + 1> <out png>
      <dataset,...> [reduced]
Settings from the PRISM_* environment, as for the fit. Run from validation/.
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
    directory, fit_npz, c0, c1, out, shown = sys.argv[1:7]
    reduced = len(sys.argv) > 7 and sys.argv[7] == 'reduced'
    M.ROOM0 = 1e6
    P = M.prepare(directory, (int(c0), int(c1)))
    if reduced:
        import prism_share_reduced as R
        prob = R.ReducedProblem(P, M.DATASETS)
    else:
        prob = M.Problem(P, M.DATASETS)
    v = prob.unpack(jnp.asarray(np.load(fit_npz)['theta']))
    b, g, full, knee, bloom = prob.physical(v)
    shown = shown.split(',')
    fig, axes = plt.subplots(1, len(shown), figsize=(4.5*len(shown), 4), squeeze=False)
    for ax, t in zip(axes[0], shown):
        i = M.DATASETS.index(t)
        xd = P['states'][t]['x']
        n = len(xd)
        xm = np.asarray(M.simulate(prob.lam(v, t), b, g, full, knee, bloom, n, prob.n_sub[t],
                                   v['tau'][i]))
        zero = np.zeros((1,) + prob.shape)
        k0 = 1 if n > 3 else 0
        for x, style, name in ((xd, 'o', 'data'), (xm, 'x', 'model')):
            inc = np.diff(np.r_[zero, x], axis=0)
            growth = inc[-1]/np.where(np.abs(inc[k0]) > 1, inc[k0], np.nan) - 1
            core = np.argmax(xd[0], 0)                                # brightest row per column
            off = np.arange(prob.shape[0])[:, None] - core[None]
            ok = P['use'] & (xd[-1] < 40e3) & (xd[0] > 100)
            ax.plot(off[ok] + (0.15 if name == 'model' else -0.15), 100*growth[ok], style,
                    ms=4, alpha=0.6, label=name)
        ax.axhline(0, color='k', lw=0.5)
        ax.set_xlabel('row offset from the core row')
        ax.set_ylabel(f'increment growth, group {n} vs {k0 + 1} (%)')
        ax.set_title(t, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print('saved', out)


if __name__ == '__main__':
    main()
