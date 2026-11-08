"""Is a per-pixel curve departure needed? Residuals of the wall fit (wall_w1), data minus model in recorded counts,
for groups before the pixel fills. If they have a column pattern that repeats between stars, grows with the pixel's
own charge and follows the measured slope factor, the model lacks a per-pixel term. Rows 14 and 16 are the control.
Run from validation/. Output: prism_multi/doc/pixel/residuals_wall_w1.png, runs/prism_multi/pixel/residuals.txt.
"""
import sys
from pathlib import Path

import numpy as np

src = open(Path(__file__).resolve().parent/'pixel_plots.py').read()
sys.argv = ['pixel_plots.py', 'wall_w1']
exec(src[:src.index('# 1. observed against linear')])
from scipy.ndimage import median_filter  # noqa: E402

NICE = {'trappist1a': 'TRAPPIST-1 visit 1', 'trappist1b': 'TRAPPIST-1 visit 2', 'trappist1c': 'TRAPPIST-1 visit 3', 'trappist1d': 'TRAPPIST-1 visit 4', 'hats72': 'HATS-72',
        'toi3714': 'TOI-3714', 'toi3984': 'TOI-3984', 'kepler51': 'Kepler-51', 'lp791': 'LP 791-18', 'ph2a': 'PH2', 'wasp6': 'WASP-6', 'wasp19a': 'WASP-19', 'wasp39': 'WASP-39 (held out)'}
lines = []


def say(s):
    lines.append(s)
    print(s, flush=True)


hp = lambda y: y - median_filter(y, 9, mode='nearest')
fit = (cols >= C0) & (cols < C1)
R = {}
for k in TRAIN + ['wasp39']:
    m = V[k]
    ng = m.shape[0]
    tk = np.arange(1., ng + 1.)
    tk[0] += tau
    Sk = np.asarray(model_t(jnp.asarray(LAM[k]), jnp.asarray(tk))[0])
    R[k] = (m - recorded(Sk), m)


def pattern(k, row, lo=2e4, hi=5e4):
    """Residual as % of the pixel's own counts at the last group with counts in [lo, hi), per column; NaN otherwise."""
    res, m = R[k]
    i = list(rows).index(row)
    out = np.full(NC, np.nan)
    for j in range(NC):
        g = np.nonzero((m[:, i, j] >= lo) & (m[:, i, j] < hi))[0]
        if len(g):
            out[j] = 100*res[g[-1], i, j]/m[g[-1], i, j]
    return out


bright = [k for k in TRAIN if np.nanmax(V[k][:, list(rows).index(15)][:, fit]) > 3e4]
say(f'visits whose row-15 pixels reach 20-50 kDN before filling: {bright}')
pats = {}
for row in (14, 15, 16):
    P = {k: pattern(k, row) for k in bright + ['wasp39']}
    usable = [k for k in P if np.isfinite(P[k][fit]).sum() > 20]
    rr = []
    for a in range(len(usable)):
        for b in range(a + 1, len(usable)):
            x, y = P[usable[a]][fit], P[usable[b]][fit]
            g = np.isfinite(x) & np.isfinite(y)
            if g.sum() > 15:
                rr.append(np.corrcoef(hp(np.nan_to_num(x))[g], hp(np.nan_to_num(y))[g])[0, 1])
    sd = np.nanmedian([np.nanstd(hp(np.nan_to_num(P[k]))[fit][np.isfinite(P[k][fit])]) for k in usable]) if usable else np.nan
    say(f'row {row}: {len(usable)} visits with data; residual pattern sd {sd:.2f}% of counts; correlation between visits, median {np.median(rr) if rr else np.nan:+.2f} ({len(rr)} pairs)')
    pats[row] = (P, usable)
P15, us15 = pats[15]
train15 = [k for k in us15 if k != 'wasp39']
mean_tr = np.nanmean([hp(np.nan_to_num(P15[k])) for k in train15], axis=0)
w39 = hp(np.nan_to_num(P15['wasp39']))
g = fit & np.isfinite(P15['wasp39'])
say(f'held-out WASP-39 row 15 against the mean of {len(train15)} training visits: r {np.corrcoef(w39[g], mean_tr[g])[0, 1]:+.2f}')
km = np.load('runs/prism_multi/brainstorm/wasp39_kappa.npz')
kap = np.interp(cols, km['wasp39_cols'], km['wasp39_k'])
kh = hp(kap)
say(f'measured slope factor pattern of WASP-39 against its row-15 residual pattern: r {np.corrcoef(kh[g], w39[g])[0, 1]:+.2f}; against the training mean: r {np.corrcoef(kh[g], mean_tr[g])[0, 1]:+.2f}')
cc = np.load(OUT/'core_curves.npz')
dep40 = (cc['row15'][:, 0]*(4e4/SC)**2 + cc['row15'][:, 1]*(4e4/SC)**3)*SC/4e4*100
dep40 = np.interp(cols, cc['cols'], dep40)
say(f'earlier per-pixel curves (12 other stars, no WASP-39) at 40 kDN against the training residual mean: r {np.corrcoef(hp(dep40)[fit], mean_tr[fit])[0, 1]:+.2f}')
# where does the model put row 15's curvature? onsets, neighbours and the column sum
i15 = list(rows).index(15)
q15 = hp(Q_p[i15])
rs = np.abs(rows - 15) <= 5


def colsum_pattern(k, lo=2e4, hi=5e4):
    """Column-sum residual (rows 15 +- 5) as % of the column sum, at the last group where row 15 is in [lo, hi)."""
    res, m = R[k]
    out = np.full(NC, np.nan)
    for j in range(NC):
        g = np.nonzero((m[:, i15, j] >= lo) & (m[:, i15, j] < hi))[0]
        if len(g):
            out[j] = 100*res[g[-1], rs, j].sum()/m[g[-1], rs, j].sum()
    return out


def neigh_pattern(k, lo=2e4, hi=5e4):
    res, m = R[k]
    out = np.full(NC, np.nan)
    for j in range(NC):
        g = np.nonzero((m[:, i15, j] >= lo) & (m[:, i15, j] < hi))[0]
        if len(g):
            out[j] = (res[g[-1], i15 - 1, j] + res[g[-1], i15 + 1, j])/m[g[-1], i15, j]*100
    return out


CS = {k: colsum_pattern(k) for k in us15}
NB = {k: neigh_pattern(k) for k in us15}
rr = []
for a_ in range(len(us15)):
    for b_ in range(a_ + 1, len(us15)):
        x, y = CS[us15[a_]][fit], CS[us15[b_]][fit]
        gg = np.isfinite(x) & np.isfinite(y)
        if gg.sum() > 15:
            rr.append(np.corrcoef(hp(np.nan_to_num(x))[gg], hp(np.nan_to_num(y))[gg])[0, 1])
cs_mean = np.nanmean([hp(np.nan_to_num(CS[k])) for k in train15], axis=0)
nb_mean = np.nanmean([hp(np.nan_to_num(NB[k])) for k in train15], axis=0)
say(f'column-sum residual pattern (rows 10-20), % of the column: sd {np.nanmedian([np.nanstd(hp(np.nan_to_num(CS[k]))[fit]) for k in us15]):.2f}%; between visits median r {np.median(rr):+.2f} ({len(rr)} pairs)')
cs39 = hp(np.nan_to_num(CS['wasp39']))
say(f'  WASP-39 column-sum residual against the training mean: r {np.corrcoef(cs39[g], cs_mean[g])[0, 1]:+.2f}; against the measured slope factor pattern: r {np.corrcoef(cs39[g], kh[g])[0, 1]:+.2f}; training mean against the factor: r {np.corrcoef(cs_mean[g], kh[g])[0, 1]:+.2f}')
say(f'  row-15 onset pattern against: neighbours (rows 14 + 16) residual mean r {np.corrcoef(q15[fit], nb_mean[fit])[0, 1]:+.2f}; column-sum residual mean r {np.corrcoef(q15[fit], cs_mean[fit])[0, 1]:+.2f}; measured factor r {np.corrcoef(q15[g], kh[g])[0, 1]:+.2f}')
say(f'  neighbours residual mean against column-sum residual mean: r {np.corrcoef(nb_mean[fit], cs_mean[fit])[0, 1]:+.2f}')
# figure
fig = plt.figure(figsize=(12, 10.5))
gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1, 1.05])
a = fig.add_subplot(gs[0, :])
cm = plt.get_cmap('viridis')
for n_, k in enumerate(train15):
    a.plot(cols[fit], hp(np.nan_to_num(P15[k]))[fit], lw=1, color=cm(n_/max(len(train15) - 1, 1)), alpha=0.75, label=NICE[k])
a.plot(cols[fit], w39[fit], color='#22211f', lw=2.6, label='WASP-39 (held out)')
a.axhline(0, color=INK2, lw=0.8)
a.set_xlabel('column')
a.set_ylabel('data minus model (% of counts)')
a.set_title('Brightest row (15), group with 20-50 kDN before filling: residual of the wall model, about a 9-column median')
a.legend(ncol=5, fontsize=8, loc='lower left')
a = fig.add_subplot(gs[1, 0])
k1, k2 = train15[0], train15[-1]
for row, col_, mk in ((15, BLUE, 'o'), (14, ORANGE, 's'), (16, TEAL, '^')):
    P, us = pats[row]
    if k1 in us and k2 in us:
        x, y = hp(np.nan_to_num(P[k1]))[fit], hp(np.nan_to_num(P[k2]))[fit]
        gg = np.isfinite(P[k1][fit]) & np.isfinite(P[k2][fit])
        a.plot(x[gg], y[gg], mk, ms=5, color=col_, label=f'row {row}: r {np.corrcoef(x[gg], y[gg])[0, 1]:+.2f}')
a.axhline(0, color=INK2, lw=0.6)
a.axvline(0, color=INK2, lw=0.6)
a.set_xlabel(f'{NICE[k1]}: residual (%)')
a.set_ylabel(f'{NICE[k2]}: residual (%)')
a.set_title('Same pixel, two different stars')
a.legend(fontsize=8)
a = fig.add_subplot(gs[1, 1])
a.plot(kh[g]*100, w39[g], 'o', ms=5, color=BLUE)
a.axhline(0, color=INK2, lw=0.6)
a.axvline(0, color=INK2, lw=0.6)
a.set_xlabel('measured slope factor pattern, WASP-39 (%)')
a.set_ylabel('WASP-39 row-15 residual (%)')
a.set_title(f'Does it set the depth pattern?  r {np.corrcoef(kh[g], w39[g])[0, 1]:+.2f}')
a = fig.add_subplot(gs[2, :])
for n_, k in enumerate(train15):
    a.plot(cols[fit], hp(np.nan_to_num(CS[k]))[fit], lw=1, color=cm(n_/max(len(train15) - 1, 1)), alpha=0.75)
a.plot(cols[fit], cs39[fit], color='#22211f', lw=2.6, label='WASP-39 column-sum residual (held out)')
a.plot(cols[fit], 100*kh[fit]*np.nanstd(cs39[fit])/np.nanstd(100*kh[fit]), color=ORANGE, lw=1.6, ls='--', label='measured slope factor pattern (scaled)')
a.axhline(0, color=INK2, lw=0.8)
a.set_xlabel('column')
a.set_ylabel('data minus model (% of column)')
a.set_title('Column sums (rows 10-20) at the same group: what the depth sees; thin lines: training visits')
a.legend(fontsize=8, loc='lower left')
fig.tight_layout()
fig.savefig(DOC/'residuals_wall_w1.png', dpi=130)
(OUT/'residuals.txt').write_text('\n'.join(lines) + '\n')
