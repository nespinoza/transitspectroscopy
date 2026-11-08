"""Where is the static misfit? Residuals (data minus model, recorded DN) of a per-pixel fit, pooled over all pixels
and visits, groups before a pixel fills, against group number, the pixel's own charge and its neighbours' charge.
Shown for the fit as is (near-L1 light fit) and with each pixel's light refitted with a squared loss.
  python prism_multi/pixel_resid_state.py wall_<tag>     from validation/
Output: prism_multi/doc/pixel/resid_state_<tag>.png, runs/prism_multi/pixel/resid_state_<tag>.txt
"""
import sys
from pathlib import Path

import numpy as np

TAGARG = sys.argv[1]
src = open(Path(__file__).resolve().parent/'pixel_plots.py').read()
sys.argv = ['pixel_plots.py', TAGARG]
exec(src[:src.index('# 1. observed against linear')])
NICE = {'trappist1a': 'TRAPPIST-1 visit 1', 'trappist1b': 'TRAPPIST-1 visit 2', 'trappist1c': 'TRAPPIST-1 visit 3', 'trappist1d': 'TRAPPIST-1 visit 4', 'hats72': 'HATS-72',
        'toi3714': 'TOI-3714', 'toi3984': 'TOI-3984', 'kepler51': 'Kepler-51', 'lp791': 'LP 791-18', 'ph2a': 'PH2', 'wasp6': 'WASP-6', 'wasp19a': 'WASP-19', 'wasp39': 'WASP-39 (held out)'}
lines = []


def say(s):
    lines.append(s)
    print(s, flush=True)


VIS = TRAIN + ['wasp39']
rows_all = []
for k in VIS:
    m = V[k]
    ng = m.shape[0]
    tk = np.arange(1., ng + 1.)
    tk[0] += tau
    tkj = jnp.asarray(tk)
    LX = jnp.asarray(lin_np(m))
    f2 = jax.jit(jax.value_and_grad(lambda l: jnp.sum(((LX - model_t(jnp.exp(l), tkj)[0])/SIG)**2*ins[None])))
    r2 = minimize(lambda w: tuple(np.asarray(a, float).ravel() if a.ndim else float(a) for a in f2(jnp.asarray(w.reshape(NR, NC)))),
                  np.log(LAM[k]).ravel(), jac=True, method='L-BFGS-B', options=dict(maxiter=3000))
    lam2 = np.exp(r2.x.reshape(NR, NC))
    for lab, lam in (('robust', LAM[k]), ('squared', lam2)):
        X = recorded(np.asarray(model_t(jnp.asarray(lam), tkj)[0]))
        res = m - X
        nb = np.maximum.reduce([np.roll(m, s_, axis=a_) for s_, a_ in ((1, 1), (-1, 1), (1, 2), (-1, 2))])
        prev = np.r_[np.zeros((1, NR, NC)), m[:-1]]
        ok = inside[None] & (m < 5.3e4) & (prev < 5.3e4)
        g_idx = np.broadcast_to(np.arange(1, ng + 1)[:, None, None], m.shape)
        rr_ = np.broadcast_to(np.abs(rows - 15)[None, :, None], m.shape)
        ra_ = np.broadcast_to(rows[None, :, None], m.shape)
        for a in zip(res[ok], m[ok], nb[ok], g_idx[ok], rr_[ok], ra_[ok]):
            rows_all.append((lab, k) + tuple(float(v) for v in a))
    say(f'{k}: refit with squared loss, change in light median {np.median(np.abs(lam2/LAM[k] - 1))*1e6:.0f} ppm')
lab_ = np.array([r[0] for r in rows_all])
vis_ = np.array([r[1] for r in rows_all])
A = np.array([r[2:] for r in rows_all])      # res, own, neighbour max, group, |row - 15|
med = lambda v: (np.median(v), np.percentile(v, 25), np.percentile(v, 75), len(v))
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
CL = {'robust': (BLUE, '-', 'o'), 'squared': (ORANGE, '--', 's')}
# 1. residual against group, own charge classes
a = ax[0, 0]
classes = ((0, 2e3, 'own < 2 kDN'), (2e3, 1e4, '2-10 kDN'), (1e4, 3e4, '10-30 kDN'), (3e4, 5.3e4, '30-53 kDN'))
shades = ['#9ec5ef', '#5a9be0', '#2a78d6', '#1b4f8f']
say('residual (DN, median [25-75%]) by group and own charge, robust fit / squared loss:')
for (lo, hi, nm), sh in zip(classes, shades):
    for lab in ('robust', 'squared'):
        out = []
        for g in range(1, 7):
            s_ = (lab_ == lab) & (A[:, 1] >= lo) & (A[:, 1] < hi) & (A[:, 3] == g)
            out.append(med(A[s_, 0]) if s_.sum() > 20 else (np.nan, np.nan, np.nan, 0))
        out = np.array(out)
        a.plot(np.arange(1, 7), out[:, 0], CL[lab][1], marker=CL[lab][2], ms=4, lw=1.5, color=sh, label=nm if lab == 'robust' else None)
        say(f'  {nm:12s} {lab:8s}: ' + ' '.join(f'g{g + 1} {v[0]:+6.1f} [{v[1]:+5.0f} {v[2]:+5.0f}] n{int(v[3])}' for g, v in enumerate(out) if v[3]))
a.axhline(0, color=INK2, lw=0.8)
a.set_xlabel('group')
a.set_ylabel('data minus model (DN)')
a.set_title('Against group, by the pixel\'s own charge (solid: fit as is; dashed: squared loss)')
a.legend(fontsize=8)
a.set_ylim(-150, 150)
# 2. against own charge, by group
a = ax[0, 1]
bins = np.array([0, 500, 1e3, 2e3, 4e3, 7e3, 1e4, 1.5e4, 2e4, 2.5e4, 3e4, 3.5e4, 4e4, 4.5e4, 5e4, 5.3e4])
gc = [BLUE, TEAL, ORANGE, '#8a5fbf', '#b0468a']
for g in range(1, 6):
    for lab in ('robust',):
        y = []
        xc = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            s_ = (lab_ == lab) & (A[:, 3] == g) & (A[:, 1] >= lo) & (A[:, 1] < hi)
            if s_.sum() > 20:
                y.append(np.median(A[s_, 0]))
                xc.append(0.5*(lo + hi))
        a.plot(np.array(xc)/1e3, y, 'o-', ms=4, color=gc[g - 1], label=f'group {g}')
a.axhline(0, color=INK2, lw=0.8)
a.set_xscale('symlog', linthresh=2)
a.set_xlabel('the pixel\'s own recorded counts (kDN)')
a.set_ylabel('median data minus model (DN)')
a.set_title('Against own charge, by group (fit as is)')
a.legend(fontsize=8)
# 3. low-charge pixels against neighbour charge
a = ax[1, 0]
nbins = np.array([0, 2e3, 5e3, 1e4, 2e4, 3e4, 4e4, 5e4, 5.3e4, 7e4])
say('own < 20 kDN: residual by brightest neighbour (robust): ')
for lab in ('robust', 'squared'):
    y, xc = [], []
    for lo, hi in zip(nbins[:-1], nbins[1:]):
        s_ = (lab_ == lab) & (A[:, 1] < 2e4) & (A[:, 2] >= lo) & (A[:, 2] < hi)
        if s_.sum() > 20:
            y.append(med(A[s_, 0]))
            xc.append(0.5*(lo + hi))
    y = np.array(y)
    a.plot(np.array(xc)/1e3, y[:, 0], CL[lab][1], marker=CL[lab][2], color=CL[lab][0], label=lab)
    a.fill_between(np.array(xc)/1e3, y[:, 1], y[:, 2], color=CL[lab][0], alpha=0.12)
    if lab == 'robust':
        say('   ' + ' '.join(f'{x/1e3:.0f}k: {v[0]:+.0f} (n{int(v[3])})' for x, v in zip(xc, y)))
a.axhline(0, color=INK2, lw=0.8)
a.axvline(53, color=INK2, lw=0.8, ls=':')
a.set_xlabel('brightest of the 4 neighbours (kDN)')
a.set_ylabel('data minus model (DN)')
a.set_title('Pixels below 20 kDN, against their neighbours\' charge')
a.legend(fontsize=8)
# 4. by visit and distance from the trace, group 1 against later groups
a = ax[1, 1]
say('group 1 minus the mean of later groups, robust fit, by distance from row 15 (DN):')
for d, col_ in zip(range(0, 6), ['#22211f', BLUE, TEAL, ORANGE, '#8a5fbf', '#b0468a']):
    vals = []
    for k in VIS:
        s1 = (lab_ == 'robust') & (vis_ == k) & (A[:, 4] == d) & (A[:, 3] == 1)
        sL = (lab_ == 'robust') & (vis_ == k) & (A[:, 4] == d) & (A[:, 3] > 1)
        vals.append(np.median(A[s1, 0]) - np.median(A[sL, 0]) if s1.sum() > 5 and sL.sum() > 5 else np.nan)
    a.plot(range(len(VIS)), vals, 'o-', ms=4, color=col_, label=f'{d} rows from the trace')
    say(f'  {d} rows: ' + ' '.join(f'{v:+.0f}' for v in vals))
say('group 1 minus later groups by absolute row, robust fit (median over visits of per-visit medians), DN; and the same for the faintest pixels only (< 2 kDN):')
for r_ in range(9, 22):
    vv, vf = [], []
    for k in VIS:
        s1 = (lab_ == 'robust') & (vis_ == k) & (A[:, 5] == r_) & (A[:, 3] == 1)
        sL = (lab_ == 'robust') & (vis_ == k) & (A[:, 5] == r_) & (A[:, 3] > 1)
        if s1.sum() > 5 and sL.sum() > 5:
            vv.append(np.median(A[s1, 0]) - np.median(A[sL, 0]))
        f1, fL = s1 & (A[:, 1] < 2e3), sL & (A[:, 1] < 2e3)
        if f1.sum() > 5 and fL.sum() > 5:
            vf.append(np.median(A[f1, 0]) - np.median(A[fL, 0]))
    say(f'  row {r_}: all {np.median(vv) if vv else np.nan:+5.1f} DN (visits {len(vv)}), faint {np.median(vf) if vf else np.nan:+5.1f} DN (visits {len(vf)})')
a.set_xticks(range(len(VIS)), [NICE[k].replace('TRAPPIST-1 visit ', 'T1-') for k in VIS], rotation=60, fontsize=7)
a.axhline(0, color=INK2, lw=0.8)
a.set_ylabel('group 1 minus later groups (DN)')
a.set_title('First-group offset, per visit and distance from the trace')
a.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(DOC/f'resid_state_{TAGARG}.png', dpi=130)
(OUT/f'resid_state_{TAGARG}.txt').write_text('\n'.join(lines) + '\n')
