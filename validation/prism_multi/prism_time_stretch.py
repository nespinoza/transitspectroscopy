"""Model-free WASP-39 b depths from the count-only hypothesis: if a pixel's counted charge depends
only on the charge that has arrived (whatever the non-linearity, sharing, spill), then with the
same spatial profile in and out of transit the in-transit ramp is the out-of-transit ramp played
slower: S_in(t) = S_out((1 - delta) t). Per 0.04 um bin, S = the raw counts summed over rows and
the bin's columns (redistributed charge stays in the sum), all groups, saturated ones included;
S(t) = c + a1 t + ... + aK t^K fitted jointly to both ramps (t = group + tau) with delta free.
Compared with SOSS and with the group cut (prism_share_model.depth_bins).
  python prism_time_stretch.py <ramps dir> <out png> [first row (8)] [last row (22)] [K (4)]
      [tau (0.0)]
Run from validation/ (PRISM_DATASETS=base is enough).
"""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M                                        # noqa: E402


def stretch_depth(s_out, s_in, var_out, var_in, order, tau):
    """delta (and its sd) with S(t) a polynomial of the given order, fitted to both ramps."""
    t = np.arange(1, len(s_out) + 1) + tau
    w = 1/np.sqrt(np.r_[var_out, var_in])
    scale = s_out[-1]

    def resid(p):
        delta, c = p[0], p[1:]
        f = lambda tt: np.polyval(c[::-1], tt)*scale
        return (np.r_[f(t) - s_out, f((1 - delta)*t) - s_in])*w
    p0 = np.r_[0.02, np.polyfit(t, s_out/scale, order)[::-1]]
    p0[1] = 0.
    fit = least_squares(resid, p0, x_scale='jac')
    J = fit.jac
    cov = np.linalg.pinv(J.T @ J)*max(1., 2*np.sum(fit.fun**2)/max(len(fit.fun) - len(p0), 1))
    return fit.x[0], np.sqrt(cov[0, 0]), fit.fun


def main():
    directory, out = sys.argv[1:3]
    r_lo = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    r_hi = int(sys.argv[4]) if len(sys.argv) > 4 else 22
    order = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    tau = float(sys.argv[6]) if len(sys.argv) > 6 else 0.
    P = M.prepare(directory)
    so, si = P['states']['wasp39'], P['states']['wasp39_in']
    rows = slice(r_lo - P['r0'], r_hi + 1 - P['r0'])
    soss = {o: np.load(M.RUNS/f'soss/spectrum_self_ld_order{o}.npz') for o in (1, 2)}
    soss_depth = {round(e, 2): d for o in (2, 1) for e, d in zip(soss[o]['edges'][:-1],
                                                                 soss[o]['depth'])}
    delta = np.full(len(P['edges']) + 1, np.nan)
    sd = np.full_like(delta, np.nan)
    peak = np.full_like(delta, np.nan)
    for i in range(len(P['edges'])):
        m = P['column_bin'] == i
        m[0] = m[-1] = False                                          # ring columns
        if not m.any():
            continue
        s_out = so['x'][:, rows][:, :, m].sum((1, 2))
        s_in = si['x'][:, rows][:, :, m].sum((1, 2))
        # cumulative variance from the increment variances (independent increments)
        v_out = np.cumsum(so['var'][:, rows][:, :, m].sum((1, 2)))
        v_in = np.cumsum(si['var'][:, rows][:, :, m].sum((1, 2)))
        delta[i], sd[i], _ = stretch_depth(s_out, s_in, v_out, v_in, order, tau)
        peak[i] = so['x'][-1, rows][:, m].max()
    depths = M.depth_bins(delta, P, soss_depth, sd)
    print(f'rows {r_lo}-{r_hi}, order {order}, tau {tau}: stretch - SOSS rms '
          f"{depths['model_minus_soss_rms']:.0f} (mean {depths['model_minus_soss_mean']:.0f}); "
          f"cut - SOSS rms {depths['cut_minus_soss_rms']:.0f} (mean "
          f"{depths['cut_minus_soss_mean']:.0f})", flush=True)
    tab = depths['table']
    for row, pk in zip(tab, [peak[i] for i, e in enumerate(P['edges'])
                             if (P['column_bin'][1:-1] == i).any()]):
        print('   ', {k: x if k == 'bin' or not np.isfinite(x) else round(x)
                      for k, x in row.items()},
              f'peak {pk:.0f}', flush=True)
    wl = np.array([r['bin'] for r in tab]) + 0.02
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for key, style, label in (('soss', 'k-', 'SOSS'), ('cut', 's', 'group cut'),
                              ('model', 'o', 'time stretch (model-free)')):
        y = np.array([r[key] for r in tab])
        if key == 'model':
            axes[0].errorbar(wl, y, np.array([r['model_std'] for r in tab]), fmt=style,
                             ms=4, label=label)
        else:
            axes[0].plot(wl, y, style, ms=4, label=label)
    axes[0].set_ylabel('depth (ppm)')
    axes[0].legend(fontsize=8)
    axes[0].set_title(f'WASP-39 b, rows {r_lo}-{r_hi} summed, polynomial order {order}, '
                      f'tau {tau}', fontsize=10)
    soss_y = np.array([r['soss'] for r in tab])
    axes[1].plot(wl, np.array([r['cut'] for r in tab]) - soss_y, 's', ms=4,
                 label=f"group cut: rms {depths['cut_minus_soss_rms']:.0f}")
    axes[1].errorbar(wl, np.array([r['model'] for r in tab]) - soss_y,
                     np.array([r['model_std'] for r in tab]), fmt='o', ms=4,
                     label=f"time stretch: rms {depths['model_minus_soss_rms']:.0f}")
    axes[1].axhline(0, color='k', lw=0.5)
    axes[1].set_ylabel('- SOSS (ppm)')
    axes[1].set_xlabel('wavelength (um)')
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print('saved', out)


if __name__ == '__main__':
    main()
