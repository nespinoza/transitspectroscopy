"""Model-free column response from every dataset (step 3 of the plan): if counting depends only on
the arrived charge and a column's cross-dispersion profile is the same for every star (it is set
by the instrument at that wavelength), the column sum of the counts is one function of the arrived
charge, S_c = R_c(Lambda_cd (g + tau_d)), for all datasets d. Each dataset samples R_c at its own
brightness, filling in between the groups of the others. R_c(Q) = int_0^Q exp(h_c(q)) dq with h_c
piecewise linear (h_c(0) = 0: slope 1 at no charge, so Lambda is the arrived charge per group);
fitted per column with every Lambda_cd, tau_d shared by all columns (alternating). WASP-39 b in
and out of transit are two datasets with one tau: depth = 1 - Lambda_in/Lambda_out. An additive
offset per dataset and column takes the reset/bias deficit of the first group (one for both
WASP-39 b ramps: same visit). Datasets listed in
COLRESP_EXCLUDE (comma-separated) are left out.
  python prism_column_response.py <ramps dir> <out prefix> [first row (8)] [last row (22)]
      [knots (8)] [tau rounds (3)]
Run from validation/ with PRISM_DATASETS=all.
"""
import sys, os, json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M                                        # noqa: E402

HOT = ((14, 125), (21, 130), (9, 257))      # (row, column) hot pixels, left out of the sums
OFFSET_SCALE = 100.                         # DN per unit of the offset parameter
TIED = {'wasp39_in': 'wasp39'}              # same visit, same resets: one offset
EXCLUDE = tuple(t for t in os.environ.get('COLRESP_EXCLUDE', '').split(',') if t)

def response(h, knots, q):
    """R(q) = int_0^q exp(h) for h linear between knots (h(0) = 0), by the trapezoid rule on a
    fine grid."""
    grid = np.linspace(0, knots[-1], 2001)
    e = np.exp(np.interp(grid, knots, np.r_[0., h]))
    cum = np.r_[0., np.cumsum(0.5*(e[1:] + e[:-1])*np.diff(grid))]
    return np.interp(q, grid, cum)


def fit_column(sums, sds, taus, knots, x0=None):
    """h (knots), log Lambda and an additive offset (reset/bias, OFFSET_SCALE DN units) per
    dataset for one column; sums/sds: dict of group arrays."""
    names = list(sums)
    n_h, n_d = len(knots) - 1, len(names)
    own = [t for t in names if t not in TIED]                    # datasets with their own offset

    def unpack(p):
        off = dict(zip(own, OFFSET_SCALE*p[n_h + n_d:]))
        off.update({t: off[TIED[t]] for t in names if t in TIED})
        return p[:n_h], dict(zip(names, np.exp(p[n_h:n_h + n_d]))), off

    def resid(p):
        h, lam, off = unpack(p)
        out = []
        for t in names:
            tt = np.arange(1, len(sums[t]) + 1) + taus[t]
            out.append((response(h, knots, lam[t]*tt) + off[t] - sums[t])/sds[t])
        return np.concatenate(out)
    if x0 is None:
        x0 = np.r_[np.zeros(n_h), [np.log(max(sums[t][0], 1.)/(1 + taus[t])) for t in names],
                   np.zeros(len(own))]
    fit = least_squares(resid, x0, x_scale='jac', max_nfev=400)
    J = fit.jac
    cov = np.linalg.pinv(J.T @ J)
    h, lam, off = unpack(fit.x)
    sd_log = dict(zip(names, np.sqrt(np.clip(np.diag(cov)[n_h:n_h + n_d], 0, None))))
    return (fit.x, h, lam, off, sd_log, cov[n_h:n_h + n_d, n_h:n_h + n_d],
            float(np.sum(fit.fun**2)), fit.fun)


def main():
    directory, prefix = sys.argv[1:3]
    r_lo = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    r_hi = int(sys.argv[4]) if len(sys.argv) > 4 else 22
    n_knots = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    rounds = int(sys.argv[6]) if len(sys.argv) > 6 else 3
    P = M.prepare(directory)
    rows = slice(r_lo - P['r0'], r_hi + 1 - P['r0'])
    names = [t for t in M.DATASETS if t not in EXCLUDE] + ['wasp39_in']
    nc = P['shape'][1]
    cols = np.arange(1, nc - 1)                                       # no ring columns
    keep = np.ones(P['shape'], bool)
    for r, c in HOT:                                                  # dark charge, not light
        if 0 <= r - P['r0'] < P['shape'][0] and 0 <= c - P['c0'] < nc:
            keep[r - P['r0'], c - P['c0']] = False
    keep = keep[rows]
    sums = {t: (P['states'][t]['x'][:, rows]*keep).sum(1) for t in names}    # groups, columns
    sds = {t: np.sqrt(np.cumsum((P['states'][t]['var'][:, rows]*keep).sum(1), 0)) + 5.
           for t in names}                                             # + 5 DN floor
    top = 2*max(float(np.max(sums[t][0]))*(len(sums[t]) + 1) for t in names)
    knots = np.r_[0., np.geomspace(2e4, top, n_knots - 1)]          # beyond every sample
    taus = {t: 0. for t in names}
    x0 = {}
    for rnd in range(rounds + 1):
        res = {}
        for j in cols:
            s = {t: sums[t][:, j] for t in names}
            e = {t: sds[t][:, j] for t in names}
            x, h, lam, off, sd_log, cov, chi2, r = fit_column(s, e, taus, knots, x0.get(j))
            x0[j] = x
            res[j] = dict(h=h, lam=lam, off=off, sd_log=sd_log, cov=cov, chi2=chi2, n=len(r))
        tot = sum(r['chi2'] for r in res.values())
        print(f'round {rnd}: chi2/obs {tot/sum(r["n"] for r in res.values()):.2f}; tau '
              f'{ {t: round(v, 3) for t, v in taus.items()} }', flush=True)
        if rnd == rounds:
            break
        # tau per dataset (wasp39_in shares wasp39's), one at a time on a grid, h and Lambda
        # refitted per column only through a fast local Lambda update
        for t in names[:-1]:
            grid = taus[t] + np.linspace(-0.1, 0.1, 21)
            cost = []
            for tau in grid:
                c = 0.
                for j in cols:
                    h = res[j]['h']
                    group = [t, 'wasp39_in'] if t == 'wasp39' else [t]
                    for u in group:
                        tt = np.arange(1, len(sums[u]) + 1) + tau
                        lam, off = res[j]['lam'][u], res[j]['off'][u]
                        f = lambda ll: np.nan_to_num(
                            (response(h, knots, np.exp(np.clip(ll, -5, 20))*tt) + off
                             - sums[u][:, j])
                            / sds[u][:, j], nan=1e6, posinf=1e6, neginf=-1e6)
                        start = np.clip(np.nan_to_num(np.log(lam), nan=10.), -5, 20)
                        fit = least_squares(f, [start], max_nfev=30)
                        c += np.sum(fit.fun**2)
                cost.append(c)
            taus[t] = float(grid[int(np.argmin(cost))])
            if t == 'wasp39':
                taus['wasp39_in'] = taus[t]
    # depths per bin
    soss = {o: np.load(M.RUNS/f'soss/spectrum_self_ld_order{o}.npz') for o in (1, 2)}
    soss_depth = {round(e, 2): d for o in (2, 1) for e, d in zip(soss[o]['edges'][:-1],
                                                                 soss[o]['depth'])}
    delta = np.full(len(P['edges']) + 1, np.nan)
    sd = np.full_like(delta, np.nan)
    i_in, i_out = names.index('wasp39_in'), names.index('wasp39')
    for i in range(len(P['edges'])):
        js = [j for j in cols if P['column_bin'][j] == i]
        if not js:
            continue
        lin = sum(res[j]['lam']['wasp39_in'] for j in js)
        lout = sum(res[j]['lam']['wasp39'] for j in js)
        delta[i] = 1 - lin/lout
        var = sum((res[j]['lam']['wasp39_in']/lout)**2*(
            res[j]['cov'][i_in, i_in] + res[j]['cov'][i_out, i_out]
            - 2*res[j]['cov'][i_in, i_out]) for j in js)
        sd[i] = np.sqrt(var)
    depths = M.depth_bins(delta, P, soss_depth, sd)
    print(f"column response - SOSS rms {depths['model_minus_soss_rms']:.0f} (mean "
          f"{depths['model_minus_soss_mean']:.0f}); cut - SOSS rms "
          f"{depths['cut_minus_soss_rms']:.0f} (mean {depths['cut_minus_soss_mean']:.0f})",
          flush=True)
    for row in depths['table']:
        print('   ', {k: x if k == 'bin' or not np.isfinite(x) else round(x)
                      for k, x in row.items()}, flush=True)
    chi2_col = np.array([res[j]['chi2']/res[j]['n'] for j in cols])
    np.savez(f'{prefix}.npz', cols=cols + P['c0'], chi2_col=chi2_col, knots=knots,
             h=np.array([res[j]['h'] for j in cols]),
             lam=np.array([[res[j]['lam'][t] for t in names] for j in cols]), names=names,
             taus=json.dumps(taus), depths=json.dumps(depths))
    tab = depths['table']
    wl = np.array([r['bin'] for r in tab]) + 0.02
    fig, axes = plt.subplots(3, 1, figsize=(10, 10))
    soss_y = np.array([r['soss'] for r in tab])
    axes[0].plot(wl, np.array([r['cut'] for r in tab]) - soss_y, 's', ms=4,
                 label=f"group cut: rms {depths['cut_minus_soss_rms']:.0f}")
    axes[0].errorbar(wl, np.array([r['model'] for r in tab]) - soss_y,
                     np.array([r['model_std'] for r in tab]), fmt='o', ms=4,
                     label=f"column response: rms {depths['model_minus_soss_rms']:.0f}")
    axes[0].axhline(0, color='k', lw=0.5)
    axes[0].set_ylabel('depth - SOSS (ppm)')
    axes[0].set_xlabel('wavelength (um)')
    axes[0].legend(fontsize=8)
    axes[0].set_title(f'WASP-39 b: rows {r_lo}-{r_hi} summed, one response per column '
                      f'from {len(names) - 1} datasets', fontsize=10)
    axes[1].plot(cols + P['c0'], chi2_col, '.')
    axes[1].set_yscale('log')
    axes[1].set_xlabel('column')
    axes[1].set_ylabel('chi2/obs per column')
    j = cols[np.argmin(np.abs(cols + P['c0'] - 106))]
    q = np.linspace(0, 6e5, 400)
    axes[2].plot(q, response(res[j]['h'], knots, q), 'k-', lw=1, label='R_c')
    for k, t in enumerate(names):
        tt = np.arange(1, len(sums[t]) + 1) + taus[t]
        axes[2].plot(res[j]['lam'][t]*tt, sums[t][:, j] - res[j]['off'][t], 'o', ms=3,
                     color=f'C{k % 10}',
                     label=t)
    axes[2].set_xlabel(f'arrived column charge (DN), column {j + P["c0"]}')
    axes[2].set_ylabel('counted column sum (DN)')
    axes[2].set_xlim(0, 6e5)
    axes[2].legend(fontsize=6, ncol=3)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f'{prefix}.png', dpi=110)
    print('saved', prefix)


if __name__ == '__main__':
    main()
