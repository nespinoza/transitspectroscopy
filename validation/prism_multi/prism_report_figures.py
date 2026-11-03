"""Figures for the progress report (doc/report): (1) the charge-dependent ingredients of a
reduced fit at the core pixel, with the CRDS 0024 / 0022 non-linearity for comparison; (2) chi2
+ prior of the fits so far; (3) the profile of the linear vertical sharing, chi2/obs per dataset.
  python prism_report_figures.py <reduced fit npz> <profile npz low> <profile npz high> <out dir>
Settings from the PRISM_* environment, as for the fit. Run from validation/.
"""
import sys, json
from pathlib import Path
import numpy as np
import jax.numpy as jnp
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M                                        # noqa: E402
import prism_share_reduced as R                                      # noqa: E402
from prism_joint_model import ROWS                                   # noqa: E402

CORE = (7, 8)                                       # window row, column of a core pixel (col 107)


def ingredients(fit_npz, out):
    M.ROOM0 = 1e6
    P = M.prepare('runs/prism_multi', (100, 113))
    prob = R.ReducedProblem(P, M.DATASETS)
    v = prob.unpack(jnp.asarray(np.load(fit_npz)['theta']))
    b, g, full, knee, bloom = (np.asarray(x) for x in prob.physical(v))
    q = np.linspace(0, 5.8e4, 300)
    u = q/M.U
    r, c = CORE
    fg = np.clip(sum(g[k, r, c]*u**(k + 1) for k in range(len(g))), 0, 1)
    share = [1 - np.exp(-np.maximum(sum(b[o, k, r, c]*u**p for k, p in
                                        enumerate((1, 2, M.SHARE_POW)[:b.shape[1]])), 0))
             for o in range(3)]
    s = np.where(q < full[r, c], np.exp(-(full[r, c] - q)/knee[0]), 1.)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    ax = axes[0]
    ax.plot(q/1e3, fg, 'k-', lw=2, label='fit (stage 6)')
    for name, base, style in (('0024', 64, 'C0--'), ('0022', 959, 'C1--')):
        lin = fits.getdata(M.CRDS/f'jwst_nirspec_linearity_{name}.fits', 'COEFFS').astype(float)
        cc = lin[:, base + ROWS[0] - 1 + r, 1024 + 99 + c]
        d1 = sum(k*cc[k]*q**(k - 1) for k in range(1, len(cc)))
        ax.plot(q/1e3, 1 - cc[1]/d1, style, label=f'CRDS {name} (1 - c1/crds\')')
    ax.set_xlabel('charge Q (kDN)')
    ax.set_ylabel('fraction of a new electron not recorded')
    ax.set_title('response non-linearity f_g (core pixel)', fontsize=10)
    ax.set_ylim(0, 0.5)
    ax.legend(fontsize=8)
    ax = axes[1]
    for o, name in enumerate(('along the row (h)', 'across rows (v)', 'diagonal (d)')):
        ax.plot(q/1e3, share[o], lw=2, label=name)
    ax.set_xlabel('charge Q (kDN)')
    ax.set_ylabel('fraction of arriving charge shared')
    ax.set_title('sharing f_o (one law for every pixel)', fontsize=10)
    ax.legend(fontsize=8)
    ax = axes[2]
    ax.plot(q/1e3, s, 'C3-', lw=2)
    ax.set_xlabel('charge Q (kDN)')
    ax.set_ylabel('fraction refused')
    ax.set_title(f'refusal near full well (F {full[r, c]/1e3:.1f} kDN, L {knee[0]:.0f} DN)',
                 fontsize=10)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f'{out}/ingredients_stage6.png', dpi=130)


def progression(out):
    stages = ['stage 2\nper-pixel\nsharing', 'stage 4\nglobal\nsharing', 'stage 5\n+ u^6 term',
              'stage 6\n+ linear seed']
    vals = [5.71e6, 1.143e7, 9.99e6, 7.93e6]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.bar(range(4), np.array(vals)/1e6, color=['0.6', 'C0', 'C0', 'C0'])
    for i, x in enumerate(vals):
        ax.text(i, x/1e6 + 0.15, f'{x/1e6:.2f}', ha='center', fontsize=9)
    ax.set_xticks(range(4))
    ax.set_xticklabels(stages, fontsize=8)
    ax.set_ylabel('chi2 + prior (millions)')
    ax.set_title('17 datasets, columns 100-112 (lower is better)', fontsize=10)
    ax.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(f'{out}/progression.png', dpi=130)


def profile(low, high, out):
    lo, hi = (json.loads(str(np.load(f)['chi2'])) for f in (low, high))
    names = sorted(lo, key=lambda t: hi[t]/lo[t])
    ratio = np.array([hi[t]/lo[t] for t in names])
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(range(len(names)), ratio, color=np.where(ratio < 1, 'C2', 'C3'))
    ax.axhline(1, color='k', lw=0.8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=60, fontsize=8)
    ax.set_ylabel('chi2/obs: b1 = 0.074 over b1 = 0.021')
    ax.set_title('linear vertical sharing held fixed, all else refitted (columns 105-107): '
                 'green = stronger term fits better', fontsize=9)
    ax.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(f'{out}/profile_b1.png', dpi=130)


def main():
    fit_npz, low, high, out = sys.argv[1:5]
    ingredients(fit_npz, out)
    progression(out)
    profile(low, high, out)
    print('saved', out)


if __name__ == '__main__':
    main()
