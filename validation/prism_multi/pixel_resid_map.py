"""Map of the static residual per pixel (data minus model, groups before the pixel fills, % of its counts), over
visits; whether it repeats between two halves of the visits; up against down; against onsets and lamp gain.
  python prism_multi/pixel_resid_map.py wall_<tag>     from validation/
Output: prism_multi/doc/pixel/resid_map_<tag>.png, runs/prism_multi/pixel/resid_map_<tag>.txt
"""
import sys
from pathlib import Path

import numpy as np

TAGARG = sys.argv[1]
src = open(Path(__file__).resolve().parent/'pixel_plots.py').read()
sys.argv = ['pixel_plots.py', TAGARG]
exec(src[:src.index('# 1. observed against linear')])
from scipy.ndimage import median_filter  # noqa: E402

lines = []


def say(s):
    lines.append(s)
    print(s, flush=True)


VIS = TRAIN + ['wasp39']
per_visit = {}
for k in VIS:
    m = V[k]
    tk = np.arange(1., m.shape[0] + 1.)
    tk[0] += tau
    X = recorded(np.asarray(model_t(jnp.asarray(LAM[k]), jnp.asarray(tk))[0]))
    prev = np.r_[np.zeros((1, NR, NC)), m[:-1]]
    ok = (m < 5.3e4) & (prev < 5.3e4) & (m > 300)
    frac = np.where(ok, 100*(m - X)/np.maximum(m, 1.), np.nan)
    with np.errstate(all='ignore'):
        per_visit[k] = np.nanmean(frac, axis=0)
st = np.array([per_visit[k] for k in VIS])
mapall = np.nanmedian(st, axis=0)
half_a = np.nanmedian(np.array([per_visit[k] for k in VIS[0::2]]), axis=0)
half_b = np.nanmedian(np.array([per_visit[k] for k in VIS[1::2]]), axis=0)
say(f'visits A: {VIS[0::2]}; B: {VIS[1::2]}')
win = inside.copy()
for lab, rs_ in (('rows 12-18', (rows >= 12) & (rows <= 18)), ('rows 14-16', (rows >= 14) & (rows <= 16)), ('rows 10-12, 18-20', ((rows >= 10) & (rows <= 12)) | ((rows >= 18) & (rows <= 20)))):
    s_ = win & rs_[:, None] & np.isfinite(half_a) & np.isfinite(half_b)
    say(f'{lab}: static residual sd {np.nanstd(mapall[s_]):.2f}% of counts; halves of the visits agree r {np.corrcoef(half_a[s_], half_b[s_])[0, 1]:+.2f} (n {s_.sum()})')
for r_ in range(12, 19):
    i = list(rows).index(r_)
    v = mapall[i][win[i]]
    a_, b_ = half_a[i][win[i]], half_b[i][win[i]]
    g = np.isfinite(a_) & np.isfinite(b_)
    say(f'  row {r_}: median {np.nanmedian(v):+.2f}%, sd {np.nanstd(v):.2f}%, halves r {np.corrcoef(a_[g], b_[g])[0, 1] if g.sum() > 5 else np.nan:+.2f}')
i14, i15, i16 = (list(rows).index(r) for r in (14, 15, 16))
c_ = win[i15]
say(f'row 14 against row 16 across columns: r {np.corrcoef(mapall[i14][c_], mapall[i16][c_])[0, 1]:+.2f}; row 14 against row 15: {np.corrcoef(mapall[i14][c_], mapall[i15][c_])[0, 1]:+.2f}; row 16 against row 15: {np.corrcoef(mapall[i16][c_], mapall[i15][c_])[0, 1]:+.2f}')
say(f'  difference row 14 - row 16 sd {np.std(mapall[i14][c_] - mapall[i16][c_]):.2f}%, sum sd {np.std(mapall[i14][c_] + mapall[i16][c_]):.2f}% (anti-correlated if the difference dominates)')
hp = lambda y: y - median_filter(y, 9, mode='nearest')
say(f'row-15 onset (fine pattern) against row 14 residual r {np.corrcoef(hp(Q_p[i15])[c_], hp(mapall[i14])[c_])[0, 1]:+.2f}, row 16 r {np.corrcoef(hp(Q_p[i15])[c_], hp(mapall[i16])[c_])[0, 1]:+.2f}, difference 14 - 16 r {np.corrcoef(hp(Q_p[i15])[c_], hp(mapall[i14] - mapall[i16])[c_])[0, 1]:+.2f}')
km = np.load('runs/prism_multi/brainstorm/wasp39_kappa.npz')
kap = np.interp(cols, km['wasp39_cols'], km['wasp39_k'])
say(f'measured slope factor (fine pattern) against row 14 residual r {np.corrcoef(hp(kap)[c_], hp(mapall[i14])[c_])[0, 1]:+.2f}, row 16 r {np.corrcoef(hp(kap)[c_], hp(mapall[i16])[c_])[0, 1]:+.2f}, column sum of rows 13-17 r {np.corrcoef(hp(kap)[c_], hp(np.nansum(mapall[(rows >= 13) & (rows <= 17)], axis=0))[c_])[0, 1]:+.2f}')
flat = rate0[np.ix_(rows, cols)]
flat_hp = flat/median_filter(flat, size=(3, 9), mode='nearest') - 1
s_ = win & ((rows >= 10) & (rows <= 20))[:, None] & np.isfinite(mapall) & np.isfinite(flat_hp)
say(f'lamp gain (fine pattern of the slow-lamp rate) against the static residual, rows 10-20: r {np.corrcoef(flat_hp[s_], mapall[s_])[0, 1]:+.2f}; rows 14-16: r {np.corrcoef(flat_hp[s_ & ((rows >= 14) & (rows <= 16))[:, None]], mapall[s_ & ((rows >= 14) & (rows <= 16))[:, None]])[0, 1]:+.2f}')
fig, ax = plt.subplots(4, 1, figsize=(11.5, 12), sharex=True)
cmD = plt.get_cmap('RdBu_r').copy()
cmD.set_bad('#eeeeea')
lim = np.nanpercentile(np.abs(mapall[win & ((rows >= 12) & (rows <= 18))[:, None]]), 95)
for a, img, title in ((ax[0], mapall, f'Static residual per pixel, median over {len(VIS)} visits (data minus model, % of counts, groups before filling)'),
                      (ax[1], half_a, f'Visits A ({len(VIS[0::2])})'), (ax[2], half_b, f'Visits B ({len(VIS[1::2])})')):
    im = a.imshow(img, origin='lower', extent=[cols[0] - 0.5, cols[-1] + 0.5, rows[0] - 0.5, rows[-1] + 0.5], aspect='auto', cmap=cmD, vmin=-lim, vmax=lim, interpolation='nearest')
    a.set_title(title)
    a.set_ylabel('row')
    a.set_ylim(9.5, 20.5)
    a.grid(False)
    fig.colorbar(im, ax=a, label='%', pad=0.01)
a = ax[3]
cc = cols[c_]
a.plot(cc, mapall[i14][c_], 'o-', ms=4, color=BLUE, label='row 14')
a.plot(cc, mapall[i16][c_], 's-', ms=4, color=ORANGE, label='row 16')
a.plot(cc, mapall[i15][c_], '^-', ms=4, color='#22211f', label='row 15 (trace)')
a.axhline(0, color=INK2, lw=0.8)
a.set_ylabel('% of counts')
a.set_xlabel('column')
a.set_title('Rows next to the trace, by column')
a.legend(fontsize=8, ncol=3)
fig.colorbar(im, ax=a, pad=0.01).ax.set_visible(False)
fig.tight_layout()
fig.savefig(DOC/f'resid_map_{TAGARG}.png', dpi=130)
(OUT/f'resid_map_{TAGARG}.txt').write_text('\n'.join(lines) + '\n')
