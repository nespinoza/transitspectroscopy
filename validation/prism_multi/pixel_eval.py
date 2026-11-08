"""One held-out evaluation for any per-pixel fit: WASP-39 light fitted to convergence, then fit quality per value
against the training visits, dimming per group (Jacobian), column depths against SOSS with no factor, and whether
residuals in neighbours and column sums repeat between visits.
  python prism_multi/pixel_eval.py wall_<tag>     from validation/
Output: runs/prism_multi/pixel/eval_<tag>.txt
"""
import sys
from pathlib import Path

import numpy as np

TAGARG = sys.argv[1]
src = open(Path(__file__).resolve().parent/'pixel_plots.py').read()
head = src[:src.index('# 1. observed against linear')]
head = head.replace("options=dict(maxiter=4000))\nLAM['wasp39']", "options=dict(maxiter=4000))\nLAM_PRE = rl\nLAM['wasp39']")
sys.argv = ['pixel_plots.py', TAGARG]
exec(head)
import json  # noqa: E402
from scipy.ndimage import median_filter  # noqa: E402
sys.path.insert(0, str(Path('prism_multi/brainstorm').resolve()))
import soss_fine as SF  # noqa: E402

lines = []


def say(s):
    lines.append(s)
    print(s, flush=True)


rob = lambda r: np.sqrt(1 + r**2) - 1
# converge the held-out light map
v = np.log(LAM['wasp39']).ravel()
for it in range(6):
    r_ = minimize(lambda w: tuple(np.asarray(a, float).ravel() if a.ndim else float(a) for a in fo(jnp.asarray(w.reshape(NR, NC)))),
                  v, jac=True, method='L-BFGS-B', options=dict(maxiter=5000, gtol=1e-9, ftol=1e-15))
    v = r_.x
    say(f'held-out light fit, round {it + 1}: loss per value {r_.fun/(5*float(ins.sum())):.2f}, {r_.nit} iterations, {r_.message}')
    if r_.nit < 50:
        break
LAM['wasp39'] = np.exp(v.reshape(NR, NC))
per_value = {}
for k in TRAIN + ['wasp39']:
    m = V[k]
    tk = np.arange(1., m.shape[0] + 1.)
    tk[0] += tau
    S = np.asarray(model_t(jnp.asarray(LAM[k]), jnp.asarray(tk))[0])
    per_value[k] = float(np.sum(rob((lin_np(m) - S)/SIG)*inside[None])/(m.shape[0]*inside.sum()))
say('loss per value: ' + ', '.join(f'{k} {v_:.1f}' for k, v_ in per_value.items()))
say(f'training median {np.median([per_value[k] for k in TRAIN]):.1f}, range {min(per_value[k] for k in TRAIN):.1f}-{max(per_value[k] for k in TRAIN):.1f}; held-out WASP-39 {per_value["wasp39"]:.1f}')
# dimming and depths
rW, tW, first, _, _, _ = C.load_blocks(C.VISITS['wasp39'], 'runs/prism_multi/means')
keep = first >= 1000
T0 = json.load(open('runs/wasp39/juliet/white_prism.json'))['t0'] - 2400000.5
tW = tW[keep]
ci = np.searchsorted(np.arange(16, 336), cols)
Min = np.median(rW[keep][np.abs(tW - T0) < 0.035][:, :, :, ci], axis=0)
Mout = V['wasp39']
del rW
for rr, cc in C.HOT:
    if rr in rows and cc in cols:
        i, j = list(rows).index(rr), list(cols).index(cc)
        Min[:, i, j] = 0.5*(Min[:, i, j - 1] + Min[:, i, j + 1])
tk5 = jnp.arange(1., 6.).at[0].add(tau)
lamW = jnp.asarray(LAM['wasp39'])
J = np.asarray(jax.jvp(lambda l: model_t(l, tk5)[0], (lamW,), (lamW,))[1])
Sw = np.asarray(model_t(lamW, tk5)[0])
rs = np.abs(rows - 15) <= 5
LXo, LXi = lin_np(Mout), lin_np(Min)
meas = 1 - LXi[:, rs].sum(1)/LXo[:, rs].sum(1)
prd = J[:, rs].sum(1)/np.maximum(Sw[:, rs].sum(1), 1.)
for lo, hi in ((90, 105), (105, 121)):
    m_ = (cols >= lo) & (cols < hi)
    me, pr = meas[:, m_].mean(1), prd[:, m_].mean(1)
    say(f'dimming cols {lo}-{hi}: measured ' + ' '.join(f'{v_:.3f}' for v_ in me/me[0]) + '  model ' + ' '.join(f'{v_:.3f}' for v_ in pr/pr[0]))
wl = C.wavelengths(cols)
pk = Mout[:, rs].max(1)
pk = np.maximum(np.maximum(pk, np.roll(pk, 1, 1)), np.roll(pk, -1, 1))
allow = pk < 53e3
fine = np.load(SF.OUT)['fine']
truth = np.array([SF.truth_for_bins(np.array([wl[j] - 1e-3, wl[j] + 1e-3]), wl, np.eye(len(wl))[j], 2.0, fine)[0] for j in range(NC)])[:, 0]*1e6
Lsh = C.own_curve('lamp')
Lo_, Li_ = Lsh(Mout), Lsh(Min)
est = {}
for lab, Yo, Yi, use_j in (('lamp sum, no factor', Lo_, Li_, False), ('model curve, model Jacobian', LXo, LXi, True), ('lamp curve, model Jacobian', Lo_, Li_, True)):
    d_ = []
    for j in range(NC):
        n_g = allow[:, j].sum()
        tt = np.arange(1., n_g + 1)
        Y = (Yo - Yi)[:n_g, rs, j].sum(1)
        D = J[:n_g, rs, j].sum(1) if use_j else Yo[:n_g, rs, j].sum(1)
        d_.append((tt*Y).sum()/(tt*D).sum())
    est[lab] = np.array(d_)
sel = np.nonzero((cols >= C0) & (cols < C1))[0]
W_ = wl[sel]
for lab, v_ in est.items():
    x = 1e6*v_[sel] - truth[sel]
    cu = x - np.polyval(np.polyfit(W_, x, 2), W_)
    say(f'depth, {lab:30s}: mean {x.mean():+6.0f}, scatter about a quadratic {cu.std():4.0f} ppm')
for lo_, hi_ in ((90, 108), (108, 126)):
    sh = np.nonzero((cols >= lo_) & (cols < hi_))[0]
    for lab, v_ in est.items():
        x = 1e6*v_[sh] - truth[sh]
        cu = x - np.polyval(np.polyfit(wl[sh], x, 2), wl[sh])
        say(f'  columns {lo_}-{hi_ - 1}, {lab:30s}: mean {x.mean():+6.0f}, scatter {cu.std():4.0f} ppm')
kmod = np.array([(np.arange(1., allow[:, j].sum() + 1)*J[:allow[:, j].sum(), rs, j].sum(1)).sum()/(np.arange(1., allow[:, j].sum() + 1)*Sw[:allow[:, j].sum(), rs, j].sum(1)).sum() for j in range(NC)])
km = np.load('runs/prism_multi/brainstorm/wasp39_kappa.npz')
kap = np.interp(cols, km['wasp39_cols'], km['wasp39_k'])
hp = lambda y: y - median_filter(y, 9, mode='nearest')
g = (cols >= C0) & (cols < C1)
say(f'model factor pattern {100*np.std(hp(kmod)[g]):.2f}% against measured {100*np.std(hp(kap)[g]):.2f}%: r {np.corrcoef(hp(kmod)[g], hp(kap)[g])[0, 1]:+.2f}')
# do residuals still repeat?
i15 = list(rows).index(15)


def patt(k, kind):
    m = V[k]
    tk = np.arange(1., m.shape[0] + 1.)
    tk[0] += tau
    res = m - recorded(np.asarray(model_t(jnp.asarray(LAM[k]), jnp.asarray(tk))[0]))
    out = np.full(NC, np.nan)
    for j in range(NC):
        gg = np.nonzero((m[:, i15, j] >= 2e4) & (m[:, i15, j] < 5e4))[0]
        if len(gg):
            q_ = gg[-1]
            out[j] = (100*res[q_, rs, j].sum()/m[q_, rs, j].sum() if kind == 'col' else 100*(res[q_, i15 - 1, j] + res[q_, i15 + 1, j])/m[q_, i15, j])
    return out


for kind in ('col', 'nb'):
    P = {k: patt(k, kind) for k in TRAIN + ['wasp39']}
    us = [k for k in P if np.isfinite(P[k][g]).sum() > 20]
    rr = []
    for a in range(len(us)):
        for b in range(a + 1, len(us)):
            xx, yy = P[us[a]][g], P[us[b]][g]
            gg = np.isfinite(xx) & np.isfinite(yy)
            if gg.sum() > 15:
                rr.append(np.corrcoef(hp(np.nan_to_num(xx))[gg], hp(np.nan_to_num(yy))[gg])[0, 1])
    sd = np.nanmedian([np.nanstd(hp(np.nan_to_num(P[k]))[g]) for k in us])
    say(f'{"column sums" if kind == "col" else "neighbours 14+16"}: residual pattern sd {sd:.2f}%, median r between visits {np.median(rr):+.2f}')
(OUT/f'eval_{TAGARG}.txt').write_text('\n'.join(lines) + '\n')
