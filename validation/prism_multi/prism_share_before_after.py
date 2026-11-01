"""Before / after figure of a detector-model change: chi2/obs per row and dataset, the late-group
excess of each row (last group - mean of groups 2-3, data - model, over the light per group) in
the saturating datasets, and the option-B depths per column against the group cut.
  python prism_share_before_after.py <out png> <fit 1> <refusal 1> <halo 1> <option-B json 1>
      <fit 2> <refusal 2> <halo 2> <option-B json 2>
(refusal: knee or exp; halo: 0 or 1; ROOM0 1e6, Q_on fixed at 30000 as share_fine_q30000.)
Run from validation/.
"""
import sys, json
from pathlib import Path
import numpy as np
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M                                        # noqa: E402

LABELS = ('before: knee refusal, no halo', 'after: exponential refusal + row halo')


def evaluate(P, fit_npz, refusal, halo):
    M.REFUSAL, M.HALO = refusal, halo == '1'
    prob = M.Problem(P, M.DATASETS)
    v = prob.unpack(jnp.asarray(np.load(fit_npz)['theta']))
    b, g, full, knee, bloom = prob.physical(v)
    out = {}
    for i, t in enumerate(M.DATASETS):
        xd = P['states'][t]['x']
        n = xd.shape[0]
        x = np.asarray(M.simulate(prob.lam(v, t), b, g, full, knee, bloom, n, prob.n_sub[t],
                                  v['tau'][i]))
        zero = np.zeros((1,) + prob.shape)
        d, m = np.diff(np.r_[zero, xd], axis=0), np.diff(np.r_[zero, x], axis=0)
        m[0] += np.asarray(prob.put(jnp.zeros(prob.shape), 60.*v[f'e_bias_{t}']))
        white = P['white'][t].reshape(-1, *P['white'][t].shape[2:])[prob.idx]
        w = np.einsum('pkl,lp->kp', white, (d - m).reshape(n, -1)[:, prob.idx])
        chi = np.full(prob.shape, np.nan)
        chi.ravel()[prob.idx] = (w**2).mean(0)
        r = np.where(P['use'][None], d - m, np.nan)
        excess = np.nanmean((r[-1] - np.nanmean(r[1:3], 0))[:, 1:-1], 1)
        out[t] = dict(chi_row=np.nanmean(chi[:, 1:-1], 1), chi=np.nanmean(chi),
                      excess=excess/np.asarray(prob.lam(v, t))[:, 1:-1].mean(1))
    return out


def main():
    out = sys.argv[1]
    runs = [sys.argv[2:6], sys.argv[6:10]]
    M.ROOM0, M.Q_ON_FIX = 1e6, 30000.
    P = M.prepare('runs/prism_multi', (100, 113))
    rows = P['r0'] + np.arange(P['shape'][0])
    res = [evaluate(P, *r[:3]) for r in runs]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for k, t in enumerate(('wasp39', 'hats72', 'ph2a')):
        ax = axes[0, k]
        for j, rr in enumerate(res):
            ax.semilogy(rows, rr[t]['chi_row'], 'o-', color=f'C{j}',
                        label=f"{LABELS[j]} (total {rr[t]['chi']:.0f})")
        ax.set_title(f'{t} out of transit: chi2/obs per row')
        ax.set_xlabel('row')
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    for k, t in enumerate(('wasp39', 'hats72')):
        ax = axes[1, k]
        for j, rr in enumerate(res):
            ax.plot(rows, 100*rr[t]['excess'], 'o-', color=f'C{j}', label=LABELS[j])
        ax.axhline(0, color='k', lw=0.5)
        ax.set_ylim(-8, 8)
        ax.set_title(f'{t}: late-group excess (% of light/group)')
        ax.set_xlabel('row')
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    ax = axes[1, 2]
    columns = P['c0'] + 1 + np.arange(P['shape'][1] - 2)
    for j, r in enumerate(runs):
        d = json.load(open(r[3]))
        if j == 0:
            ax.plot(columns, 1e6*np.asarray(d['cut_col']), 'ks-', mfc='none', label='group cut')
        dc, cut = 1e6*np.asarray(d['delta_col']), 1e6*np.asarray(d['cut_col'])
        ax.errorbar(columns + 0.15*(j - 0.5), dc, 1e6*np.asarray(d['delta_col_err']), fmt='o',
                    color=f'C{j}', label=f'{LABELS[j].split(":")[0]}: rms vs cut '
                    f'{np.sqrt(np.mean((dc - cut)**2)):.0f} ppm, in-transit chi2/obs '
                    f"{d['chi2_in']:.0f}")
    ax.set_title('WASP-39 b depth per column (option B)')
    ax.set_xlabel('column')
    ax.set_ylabel('ppm')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print('saved', out)


if __name__ == '__main__':
    main()
