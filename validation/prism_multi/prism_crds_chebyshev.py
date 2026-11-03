"""Which parts of the non-linearity differ from pixel to pixel? For every pixel of the PRISM
region (SUB512 rows 8-23, columns 16-335), the fraction of a new electron not recorded,
f_g(Q) = 1 - c1/crds'(Q), from the two CRDS files that cover SUB512 (0024: SUB512 window, one
exposure; 0022: full frame, 25 exposures), on Q = 0..55 kDN, as a degree-6 Chebyshev series in
x = 2Q/55k - 1 (T_k bounded by 1, so a coefficient's scatter is its amplitude in f_g).
Per file: the spread of each coefficient over pixels; the principal components of the per-pixel
deviation curves f_g,p(Q) - median(Q) and the variance each explains; the spread of f_g against
Q. Between files: whether a pixel's deviation repeats (correlation per component and per Q),
i.e. whether it is a property of the pixel or measurement noise; and the shared modes (SVD of
the cross-covariance of the two files' deviations over Q): the curve shapes that differ between
pixels in the same way in both files. 0024 is ~0022 at 2.06x the
counts, so 0022 is also compared at that stretch.
  python prism_crds_chebyshev.py <out prefix>
Run from validation/. Saves <prefix>.png and <prefix>.json.
"""
import sys, json
from pathlib import Path
import numpy as np
from numpy.polynomial import chebyshev as C
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prism_joint_model import CRDS                                   # noqa: E402

ROWS, COLS = (8, 24), (16, 336)                    # SUB512 rows, columns (0-based) of the ramps
Q_MAX, DEG, STRETCH = 55e3, 6, 2.06
FILES = {'0024': 64, '0022': 958}        # file row of SUB512 row 0 (SUBSTRT2 959, 1-based)
Q = np.linspace(0, Q_MAX, 111)
X = 2*Q/Q_MAX - 1


def ghost(name, stretch=1.):
    """f_g (pixels, Q) of a CRDS file at stretch x Q; mask of usable pixels."""
    with fits.open(CRDS/f'jwst_nirspec_linearity_{name}.fits') as f:
        r0 = FILES[name] + ROWS[0]
        c = f['COEFFS'].data[:, r0:r0 + ROWS[1] - ROWS[0], 1024 + COLS[0]:1024 + COLS[1]]
        dq = f['DQ'].data[r0:r0 + ROWS[1] - ROWS[0], 1024 + COLS[0]:1024 + COLS[1]]
    c = c.reshape(len(c), -1).astype(float)
    q = stretch*Q[:, None]
    d1 = sum(k*c[k][None]*q**(k - 1) for k in range(1, len(c)))
    fg = (1 - c[1][None]/d1).T
    ok = (dq.ravel() == 0) & np.all(np.isfinite(fg), 1) & np.all(d1 > 0, 0)
    return fg, ok


def pca(dev):
    """Principal components of the deviation curves: (fraction of variance, components, scores)."""
    u, s, vt = np.linalg.svd(dev - dev.mean(0), full_matrices=False)
    return s**2/np.sum(s**2), vt, u*s


def main():
    prefix = sys.argv[1]
    fg = {}
    ok = None
    for name in FILES:
        fg[name], m = ghost(name)
        ok = m if ok is None else ok & m
    fg['0022 x2.06'], m = ghost('0022', STRETCH)
    ok &= m
    print(f'{ok.sum()} of {ok.size} pixels usable in both files', flush=True)
    summary = {}
    coefs, dev, comps = {}, {}, {}
    for name in fg:
        y = fg[name][ok]
        coefs[name] = C.chebfit(X, y.T, DEG).T                     # (pixels, DEG + 1)
        fit_rms = float(np.sqrt(np.mean((C.chebval(X, coefs[name].T) - y)**2)))
        dev[name] = y - np.median(y, 0)
        frac, vt, scores = pca(dev[name])
        comps[name] = (frac, vt, scores)
        summary[name] = dict(
            cheb_rms=fit_rms,
            coef_median=np.median(coefs[name], 0).round(5).tolist(),
            coef_sd=coefs[name].std(0).round(5).tolist(),
            coef_robust_sd=(1.4826*np.median(np.abs(coefs[name] - np.median(coefs[name], 0)),
                                             0)).round(5).tolist(),
            pca_variance=frac[:6].round(4).tolist(),
            sd_vs_Q={f'{q/1e3:.0f}k': float(dev[name][:, i].std())
                     for i, q in enumerate(Q) if i % 10 == 0})
        print(name, json.dumps(summary[name]), flush=True)
    # does a pixel's deviation repeat between the files?
    rep = {}
    for other in ('0022', '0022 x2.06'):
        a, b = dev['0024'], dev[other]
        corr_q = [float(np.corrcoef(a[:, i], b[:, i])[0, 1]) for i in range(len(Q))]
        sa = comps['0024'][2][:, :4]
        proj = (b - b.mean(0)) @ comps['0024'][1][:4].T          # same components, other file
        corr_pc = [float(np.corrcoef(sa[:, k], proj[:, k])[0, 1]) for k in range(4)]
        corr_coef = [float(np.corrcoef(coefs['0024'][:, k], coefs[other][:, k])[0, 1])
                     for k in range(DEG + 1)]
        rep[other] = dict(corr_vs_Q={f'{q/1e3:.0f}k': round(corr_q[i], 3)
                                     for i, q in enumerate(Q) if i % 10 == 0},
                          corr_pc=np.round(corr_pc, 3).tolist(),
                          corr_cheb=np.round(corr_coef, 3).tolist())
        cross = a.T @ b/len(a)                                      # (Q, Q) cross-covariance
        u, sv, vt = np.linalg.svd(cross)
        rep[other]['shared_mode_fraction'] = (sv/sv.sum())[:4].round(3).tolist()
        rep[other]['shared_mode_0024'] = u[:, :2].T
        rep[other]['shared_amplitude'] = np.sqrt(sv[:2]).round(5).tolist()
        print('0024 vs', other, json.dumps({k: x for k, x in rep[other].items()
                                             if k != 'shared_mode_0024'}), flush=True)
    modes = {k: rep[k].pop('shared_mode_0024') for k in rep}
    json.dump(dict(per_file=summary, repeat=rep, n_pixels=int(ok.sum())),
              open(f'{prefix}.json', 'w'), indent=1)

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    rng = np.random.default_rng(1)
    pick = rng.choice(ok.sum(), 60, replace=False)
    ax = axes[0, 0]
    for name, col in (('0024', 'C0'), ('0022', 'C1')):
        y = fg[name][ok]
        ax.plot(Q/1e3, y[pick].T, color=col, lw=0.4, alpha=0.5)
        ax.plot(Q/1e3, np.median(y, 0), color=col, lw=2.5, label=f'{name} (median, 60 pixels)')
    ax.set_xlabel('charge Q (kDN)')
    ax.set_ylabel('f_g = 1 - c1/crds\'(Q)')
    ax.set_title('per-pixel CRDS non-linearity', fontsize=10)
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    for name, col in (('0024', 'C0'), ('0022', 'C1'), ('0022 x2.06', 'C2')):
        ax.plot(Q/1e3, dev[name].std(0), color=col, lw=2, label=name)
        ax.plot(Q/1e3, 1.4826*np.median(np.abs(dev[name]), 0), color=col, lw=1, ls='--')
    ax.set_xlabel('charge Q (kDN)')
    ax.set_ylabel('pixel-to-pixel spread of f_g')
    ax.set_title('spread over pixels (solid: sd; dashed: robust)', fontsize=10)
    ax.legend(fontsize=8)
    ax = axes[0, 2]
    k = np.arange(DEG + 1)
    for j, (name, col) in enumerate((('0024', 'C0'), ('0022', 'C1'))):
        ax.bar(k + (j - 0.5)*0.38, summary[name]['coef_robust_sd'], 0.38, color=col, label=name)
    ax.set_xlabel('Chebyshev order k')
    ax.set_ylabel('robust sd of c_k over pixels (f_g units)')
    ax.set_title('which Chebyshev terms differ between pixels', fontsize=10)
    ax.set_yscale('log')
    ax.legend(fontsize=8)
    for j, name in enumerate(('0024', '0022')):
        ax = axes[1, j]
        frac, vt, _ = comps[name]
        for i in range(4):
            ax.plot(Q/1e3, vt[i]*np.sqrt(frac[i]), lw=2, label=f'PC{i + 1}: {100*frac[i]:.1f}%')
        ax.axhline(0, color='k', lw=0.5)
        ax.set_xlabel('charge Q (kDN)')
        ax.set_ylabel('component x sqrt(variance fraction)')
        ax.set_title(f'{name}: principal components of the pixel deviations', fontsize=10)
        ax.legend(fontsize=8)
    ax = axes[1, 2]
    inset = axes[1, 2].inset_axes([0.55, 0.08, 0.42, 0.4])
    for i, ls in enumerate(('-', '--')):
        sign = np.sign(modes['0022'][i][-1]) or 1.
        inset.plot(Q/1e3, sign*modes['0022'][i]*rep['0022']['shared_amplitude'][i], 'C1',
                   ls=ls, lw=1.5, label=f'shared mode {i + 1}')
    inset.axhline(0, color='k', lw=0.4)
    inset.set_title('shared modes (0024 vs 0022)', fontsize=7)
    inset.tick_params(labelsize=6)
    inset.legend(fontsize=5)
    for other, col in (('0022', 'C1'), ('0022 x2.06', 'C2')):
        corr = [rep[other]['corr_vs_Q'][key] for key in rep[other]['corr_vs_Q']]
        ax.plot([float(key[:-1]) for key in rep[other]['corr_vs_Q']], corr, 'o-', color=col,
                label=f'0024 vs {other}')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_ylim(-0.2, 1)
    ax.set_xlabel('charge Q (kDN, of 0024)')
    ax.set_ylabel('correlation of pixel deviations')
    ax.set_title('is a pixel\'s deviation real? (repeats in the other file)', fontsize=10)
    ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f'{prefix}.png', dpi=110)
    print('saved', prefix)


if __name__ == '__main__':
    main()
