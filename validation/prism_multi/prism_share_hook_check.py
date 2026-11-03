"""Are the fitted per-pixel hook amplitudes (prism_share_hook.py) a property of the pixels? They
were fitted without CRDS (prior mean 0), so compare them with the same pixels' projections of
the CRDS deviations (0024 and 0022, each from its region median curve) on the same mode, for
the pixels whose charge reached the hook (peak above Q_HOOK in some dataset).
  python prism_share_hook_check.py <hook fit npz> <out prefix> [first col (100)] [last col + 1]
Run from validation/. Saves <prefix>.png and <prefix>.json.
"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_hook as H                                         # noqa: E402
import prism_share_model as M                                        # noqa: E402
import prism_crds_chebyshev as CC                                    # noqa: E402

Q_HOOK = 30e3


def crds_amplitudes(r0, c0, shape):
    """Per-pixel amplitude (units of HOOK_AMP) of the first mode in each CRDS file's deviation."""
    mode = H.hook_modes()[0]
    out = {}
    for name in CC.FILES:
        fg, ok = CC.ghost(name)
        fg = np.where(ok[:, None], fg, np.nan)
        dev = fg - np.nanmedian(fg, 0)
        amp = (dev @ mode/(mode @ mode)/H.HOOK_AMP).reshape(CC.ROWS[1] - CC.ROWS[0], -1)
        i0, j0 = r0 - CC.ROWS[0], c0 - CC.COLS[0]
        out[name] = amp[i0:i0 + shape[0], j0:j0 + shape[1]]
    return out


def main():
    fit, prefix = sys.argv[1], sys.argv[2]
    cols = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (100, 113)
    P = M.prepare('runs/prism_multi', cols)
    hook = np.load(fit)['e_hook'][0]
    peak = np.max([P['states'][t]['x'][-1] for t in M.DATASETS], axis=0)
    crds = crds_amplitudes(P['r0'], P['c0'], P['shape'])
    sel = np.isfinite(hook) & (peak > Q_HOOK)
    result = dict(n_pixels=int(sel.sum()), fit_sd=float(np.std(hook[sel])))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, name in zip(axes, CC.FILES):
        m = sel & np.isfinite(crds[name])
        r = float(np.corrcoef(hook[m], crds[name][m])[0, 1])
        result[f'corr_{name}'] = r
        result[f'sd_{name}'] = float(np.std(crds[name][m]))
        ax.plot(crds[name][m], hook[m], '.')
        ax.set_xlabel(f'CRDS {name}: hook amplitude (x {H.HOOK_AMP} in f_g)')
        ax.set_ylabel('fitted hook amplitude')
        ax.set_title(f'{m.sum()} pixels above {Q_HOOK/1e3:.0f} kDN: r = {r:.2f}', fontsize=10)
        ax.grid(alpha=0.3)
    m = sel & np.isfinite(crds['0024']) & np.isfinite(crds['0022'])
    result['corr_0024_0022'] = float(np.corrcoef(crds['0024'][m], crds['0022'][m])[0, 1])
    im = axes[2].imshow(np.where(np.isfinite(hook), hook, np.nan), origin='lower',
                        cmap='coolwarm', vmin=-3, vmax=3,
                        extent=(P['c0'] - 0.5, P['c0'] + P['shape'][1] - 0.5,
                                P['r0'] - 0.5, P['r0'] + P['shape'][0] - 0.5))
    axes[2].contour(np.arange(P['shape'][1]) + P['c0'], np.arange(P['shape'][0]) + P['r0'],
                    peak, [Q_HOOK], colors='k', linewidths=0.8)
    fig.colorbar(im, ax=axes[2], label='fitted hook amplitude')
    axes[2].set_xlabel('column (0-based)')
    axes[2].set_ylabel('row (0-based)')
    axes[2].set_title(f'fitted map (contour: peak charge {Q_HOOK/1e3:.0f} kDN)', fontsize=10)
    fig.tight_layout()
    fig.savefig(f'{prefix}.png', dpi=110)
    json.dump(result, open(f'{prefix}.json', 'w'), indent=1)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
