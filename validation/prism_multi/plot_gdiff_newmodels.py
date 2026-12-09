"""Observed group differences against the newer models, pixel by pixel (peak pixel of a column and +-2 rows).
Models (all fitted jointly on every pixel of every exposure; joint_profile_edges.py):
  box curve only                     the 3-column box curve, no charge flow (reference)
  wells + coupling, parabolic edges  R2 with the row-edge light from the pixel means (held-out 0.00272)
  wells + coupling, profile edges    R2 with the row-edge light from the fitted trace profile (0.00251)
  profile + coupling 2 rows          also hands a fraction of each pixel's signal 2 rows away (0.00246; joint_reach.py)
  ... + per-pixel response           the same plus each pixel's curve scale (1 + d_p), prior 0.2 (0.00147)
For the held-out targets (TRAPPIST-1, WASP-39) every model is the one fitted WITHOUT them (a prediction); for the
others, the fit on all exposures. Each model gets its own profiled rate. Residual panel: model - data.
  python prism_multi/plot_gdiff_newmodels.py [exp ...]   (from validation/)
Output: prism_multi/doc/box_conservation/gdiff_newmodels_<exp>.png; fit cache runs/prism_multi/diff/gdiff_newmodels_fit.npz
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                       # noqa: E402
import numpy as np                                                    # noqa: E402

import flow_law as FL                                                 # noqa: E402
import joint_depletion as JD                                          # noqa: E402
import joint_profile_edges as PE                                      # noqa: E402
import joint_reach as JR                                              # noqa: E402
import joint_shared_law as SL                                         # noqa: E402

OUT = Path('runs/prism_multi/diff')
DOC = Path('prism_multi/doc/box_conservation')
CACHE = OUT/'gdiff_newmodels_fit.npz'
C_BOX = np.array([0.15621, 0.00915, 0.04069])
COLS = SL.C_CUR[:3] + SL.C_WR[:3] + SL.C_IR + SL.C_IC
MODELS = [('box', 'box curve only (no flow; residual may run off scale)', '0.55', '--'),
          ('para', 'wells + coupling, parabolic edge light', 'tab:blue', '-'),
          ('prof', 'wells + coupling, trace-profile edge light', 'tab:orange', '-'),
          ('i2', 'profile + coupling 2 rows', 'tab:red', '-'),
          ('pix', 'profile + coupling 2 rows + per-pixel response (1 + d_p)', 'tab:green', '-')]
COLS_I2 = COLS + JR.C_I2


def fits():
    if CACHE.exists():
        z = np.load(CACHE)
        return {k: z[k] for k in z.files}
    vf = FL.visit_files()
    vis = sorted(vf)
    istr = [v for v in vis if not v.startswith(JD.HELD)]
    iste = [v for v in vis if v.startswith(JD.HELD)]
    T = SL.T_of(SL.NP, COLS)
    SL.lines = []
    out = {}
    data = {v: PE.design(JD.prepare(v, vf), 'parabolic') for v in vis}
    for tag, vl in (('all', vis), ('train', istr)):
        out[f'para_{tag}'] = T @ SL.fitG(SL.gsum([data[v] for v in vl])[0], T, np.zeros(SL.NP))[0]
    del data
    data = {v: JR.design(JD.prepare(v, vf)) for v in vis}
    for key, cols in (('prof', COLS), ('i2', COLS_I2)):
        Tk = SL.T_of(JR.NP, cols)
        for tag, vl in (('all', vis), ('train', istr)):
            out[f'{key}_{tag}'] = Tk @ SL.fitG(SL.gsum([data[v] for v in vl])[0], Tk, np.zeros(JR.NP))[0]
    Tk = SL.T_of(JR.NP, COLS_I2)
    for tag, vl in (('all', vis), ('train', istr)):
        r = SL.per_pixel(data, vl, istr, iste, Tk, COLS_I2, 0.2, f'per-pixel {tag}')
        out[f'pix_{tag}'] = Tk @ r['q']
        out[f'pixd_{tag}'] = r['d']
    print('\n'.join(SL.lines), flush=True)
    del data
    np.savez(CACHE, **out)
    return out


def predict(dX, cols, ok, th, dpix=None):
    """Model group differences (profiled rate per pixel) for theta on the raw design columns."""
    corr = sum(t*c for t, c in zip(th, cols) if t != 0)
    if dpix is not None:
        g = sum(th[i]*cols[i] for i in SL.C_CUR if th[i] != 0)
        corr = corr + dpix[None]*g
    n = np.maximum(ok.sum(0), 1)
    F = ((dX - corr)*ok).sum(0)/n
    return F[None] + corr


def pick_columns(X, ok, F):
    n = ok.sum(0)
    lastlev = np.take_along_axis(X[1:], np.maximum(n - 1, 0)[None], 0)[0]
    pk = np.argmax(np.where(np.arange(24)[:, None] >= 6, X[1] - X[0], 0)*(np.arange(24)[:, None] <= 20), axis=0)
    score = np.where(n[pk, np.arange(512)] >= 3, lastlev[pk, np.arange(512)], 0)
    bad = np.zeros(512, bool)
    bad[np.clip(np.concatenate([FL.HOT + d for d in range(-3, 4)]), 0, 511)] = True
    bad[:25] = bad[-25:] = True
    score[bad] = 0
    c1 = int(np.argmax(score))
    cand = np.where((np.abs(np.arange(512) - c1) > 80) & (score > 0.5*score[c1]))[0]
    return [c1] + ([int(cand[np.argmax(score[cand])])] if len(cand) else []), pk


def plot(v, fz):
    vf = FL.visit_files()
    held = v.startswith(JD.HELD)
    tag = 'train' if held else 'all'
    P = JD.prepare(v, vf)
    _, nint = FL.levels(v, vf)
    X = P['X']
    ok, _ = FL.validity(X, JD.REACH)
    dX, cols_para = PE.columns(dict(P), 'parabolic')
    P2 = dict(P)
    _, cols_prof = PE.columns(P2, 'profile')
    cols_prof = cols_prof + JR.extra_columns(P2, X)
    thbox = np.zeros(SL.NP)
    thbox[SL.C_CUR[:3]] = C_BOX
    d = fz[f'pixd_{tag}'].reshape(24, 512)
    mod = {'box': predict(dX, cols_para, ok, thbox),
           'para': predict(dX, cols_para, ok, fz[f'para_{tag}']),
           'prof': predict(dX, cols_prof, ok, fz[f'prof_{tag}']),
           'i2': predict(dX, cols_prof, ok, fz[f'i2_{tag}']),
           'pix': predict(dX, cols_prof, ok, fz[f'pix_{tag}'], d)}
    cols, pk = pick_columns(X, ok, P['F'])
    ng = dX.shape[0]
    k = np.arange(1, ng + 1)
    fig, axs = plt.subplots(3*len(cols), 5, figsize=(18, 5.8*len(cols)), sharex=True,
                            gridspec_kw=dict(height_ratios=[2.2, 1, 0.55]*len(cols), hspace=0.14, wspace=0.3))
    for a in axs[2::3].ravel():
        a.set_visible(False)
    axs = np.delete(axs, np.s_[2::3], axis=0)
    rms = {m[0]: [] for m in MODELS}
    for ci, col in enumerate(cols):
        p = pk[col]
        for j, dr in enumerate((-2, -1, 0, 1, 2)):
            r = p + dr
            ax, axr = axs[2*ci, j], axs[2*ci + 1, j]
            o = ok[:, r, col]
            y = dX[:, r, col]
            if o.sum() < 2:
                ax.text(0.5, 0.5, 'fewer than 2 valid group differences', transform=ax.transAxes, ha='center')
                continue
            F = y[o].mean()
            sig = np.sqrt((max(F, 0) + 2*JD.RN**2)/nint)*1.2533
            ax.errorbar(k[o], y[o], sig, fmt='o', color='k', ms=4, zorder=3, label='data (valid group differences)')
            ax.plot(k[~o], y[~o], 'o', mfc='none', mec='0.6', ms=4, label='data (a pixel within +-6 rows is full)')
            for key, lab, colr, ls in MODELS:
                mm = mod[key][:, r, col]
                ax.plot(k[o], mm[o], color=colr, ls=ls, lw=1.6, label=lab)
                axr.plot(k[o], mm[o] - y[o], marker='o', color=colr, ms=3, ls=ls, lw=1.2)
                rms[key].append(np.sqrt(np.mean(((mm - y)[o]/sig)**2)))
            axr.axhline(0, color='k', lw=0.6)
            axr.fill_between(k[o], -sig, sig, color='0.85', zorder=0)
            big = max(max(np.abs(mod[key][:, r, col] - y)[o].max() for key in ('para', 'prof', 'i2', 'pix')), 2*sig)
            axr.set_ylim(-1.3*big, 1.3*big)                           # box curve may run off scale
            lev = X[1:, r, col][o][-1]
            ax.set_title(f'col {col}, row {r + 4} ({dr:+d} from peak); d_p = {d[r, col]:+.2f}\n'
                         f'level at last valid group difference {lev/1e3:.1f} kDN', fontsize=9)
            if j == 0:
                ax.set_ylabel('group difference (DN/group)')
                axr.set_ylabel('model - data (DN)')
            axr.set_xlabel('group difference k (CDS: X_k+1 - X_k)')
            axr.xaxis.set_tick_params(labelbottom=True)
            lo, hi = y[o].min(), y[o].max()
            pad = 0.15*(hi - lo) + 1
            ax.set_ylim(lo - pad, hi + pad)
    h_, l_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=9, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=3)
    short = dict(box='box', para='parabolic', prof='profile', i2='+2-row coupling', pix='+per-pixel')
    summ = ', '.join(f'{short[key]}: {np.mean(rms[key]):.1f}' for key, _, _, _ in MODELS)
    fig.suptitle(f'{v}: group differences vs models ' + ('(PREDICTED: fitted without TRAPPIST-1 and WASP-39)' if held
                                                         else '(fitted on all exposures)')
                 + f'; grey band = 1 sigma of the median ramp ({nint} integrations)\nrms (model - data)/sigma over '
                 f'these pixels: {summ}', y=1.0 if len(cols) > 1 else 1.07)
    fig.savefig(DOC/f'gdiff_newmodels_{v}.png', dpi=100, bbox_inches='tight')
    plt.close(fig)
    print(v, 'columns', cols, 'rms/sigma', summ, flush=True)


if __name__ == '__main__':
    targets = sys.argv[1:] or ['wasp39', 'trappist1_1331o001', 'kepler51']
    fz = fits()
    DOC.mkdir(parents=True, exist_ok=True)
    for v in targets:
        plot(v, fz)
