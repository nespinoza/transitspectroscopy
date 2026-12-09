"""Alam et al. (2026) diagnostic on PRISM SUB512: departure of each pixel from a line through its early groups.

Alam et al. fit a line to the first 10 groups of each pixel (G395H, ~10 kDN) and map the residuals of the later
groups: losses at the centre of the trace, excesses at its edges, and a change of that map between transit
and out of transit. PRISM SUB512 has 5 groups, so the line goes through groups 1 and 2 (group 1 + (g-1) x the
gain of group 2; static offsets cancel) and the residual is mapped at groups 3-5:
    r_g = X_g - X_1 - (g-1) (X_2 - X_1)
For the data (median of the out-of-transit blocks) over the whole 320-column window, and for the physical
model (D1 lights, same diagnostic on its predicted ramps) over the 36-column patch. Then the transit
difference r(in) - r(out), data and model (model: the lights dimmed by the depth at the selected blocks).
  python prism_multi/alam_residual_maps.py <tag> <t1new tag> <run args ...>      (from validation/)
Output: prism_multi/doc/pixel/alam_maps_<tag>.png, alam_transit_<tag>.png; runs/prism_multi/pixel/alam_maps_<tag>.txt
"""

import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

TAG, TAGN, RUNARGS = sys.argv[1], sys.argv[2], sys.argv[3:]
OUT, DOC = Path('runs/prism_multi/pixel'), Path('prism_multi/doc/pixel')
z = np.load(OUT/f'phys_{TAG}.npz')
zn = np.load(OUT/f'phys_{TAGN}.npz')

sys.argv = ['pixel_phys.py', '_alam', '0'] + RUNARGS
src = open('prism_multi/pixel_phys.py').read().split('# ---------------------------------------------------------------- fit')[0]
P = {'__name__': 'pp', '__file__': 'prism_multi/pixel_phys.py'}
exec(compile(src, 'prism_multi/pixel_phys.py', 'exec'), P)
jnp, predict = P['jnp'], P['predict']
rows, cols, NR, NC = P['rows'], P['cols'], P['NR'], P['NC']
x, h, wq = z['x'], jnp.asarray(z['h']), z['wq']
RSEL = (rows >= 11) & (rows <= 19)


def first_group(tag):
    return float(next(ln.rsplit('first group ', 1)[1].split()[0] for ln in open(OUT/f'phys_{tag}.log')
                      if 'held-out' in ln and 'first group' in ln))


VIS = {'trappist1a': ('runs/prism_multi/ramps_trappist1_1331o001', 0.006, 'TRAPPIST-1 1331 o001 (training)'),
       'trappist1new': ('runs/prism_multi/means/ramps_trappist1_9256o013', 0.007, 'TRAPPIST-1 9256 o013 (held out)'),
       'wasp39': ('runs/prism_multi/ramps_wasp39', 0.022, 'WASP-39 (held out)')}


def gains(A, axis):
    return np.diff(np.concatenate([np.zeros_like(np.take(A, [0], axis)), A], axis), axis=axis)


def resid(X):
    """X (..., groups, rows, cols) -> departure from the line through groups 1-2, groups 3.. (DN)."""
    g = np.arange(X.shape[-3])[:, None, None]
    return X - X[..., :1, :, :] - g*(X[..., 1:2, :, :] - X[..., :1, :, :])


def model_ramp(k, ng, d):
    if k == 'trappist1new':
        lam, w, fg = zn['test_light'], zn['test_wq'], (first_group(TAGN) - 1)*100
    elif k in P['idx']:
        lam, w = np.exp(x[slice(*P['idx'][k])].reshape(NR, NC)), wq
        fg = float(z['fg'][list(P['TRAIN']).index(k)])
    else:
        lam, w, fg = z['test_light'], z['test_wq'], (first_group(TAG) - 1)*100
    return np.asarray(predict(jnp.asarray(lam*(1 - d)), jnp.asarray(w), h, fg, ng)[0])


def shape(T, GA, cols_all):
    far = ((cols_all < 80) | (cols_all > 140)) & (np.median(GA, 0) > 2e3)
    w = GA[:, far].sum(1)
    w = w/np.median(w)
    sm = np.array([np.median(w[max(i - 4, 0):i + 5]) for i in range(len(w))])
    ok = np.ones(len(w), bool)
    for _ in range(4):
        base = np.polyval(np.polyfit(T[ok] - T.mean(), sm[ok], 2), T - T.mean())
        dip = 1 - sm/base
        ok = dip < 0.1*np.percentile(dip, 99)
    p = np.clip(1 - w/base, 0, None)
    p = np.array([np.median(p[max(i - 2, 0):i + 3]) for i in range(len(p))])
    p[ok] = 0.
    return p/np.percentile(p, 99)


lines, S = [], {}


def log(s):
    print(s, flush=True)
    lines.append(s)


for k, (stem, D0, name) in VIS.items():
    R, T = [], []
    for f in sorted(glob.glob(stem + '_*.npz')):
        zz = np.load(f)
        A = zz['ramps'].astype(float)
        for rr, cc in P['C'].HOT:
            if rr in zz['rows'] and cc in zz['cols']:
                i, j = list(zz['rows']).index(rr), list(zz['cols']).index(cc)
                A[:, :, i, j] = 0.5*(A[:, :, i, j - 1] + A[:, :, i, j + 1])
        R.append(A.astype(np.float32))
        T.append(zz['mid_time'])
    R, T, ca = np.concatenate(R), np.concatenate(T), zz['cols']
    ng = R.shape[1]
    p = shape(T, gains(R[:, :1], 1)[:, 0][:, RSEL].sum(1), ca)
    oot, deep = p == 0, p > 0.8
    Dd = D0*p[deep].mean()
    Xo, Xi = np.median(R[oot], 0).astype(float), np.median(R[deep], 0).astype(float)
    # error of the median in-out residual: from the block-to-block scatter of the residual
    rb = resid(R[oot].astype(float))
    sig = 1.4826*np.median(np.abs(rb - np.median(rb, 0)), 0)*1.2533*np.sqrt(1/oot.sum() + 1/deep.sum())
    jc = np.isin(ca, cols)
    Mo, Mi = model_ramp(k, ng, 0.), model_ramp(k, ng, Dd)
    # the assumed depth (D0 x shape) can be off by tens of per cent (o013: 21%): match the model to the depth the
    # data show where everything is linear (column sums, rows 11-19, end-of-group brightest pixel < 30 kDN)
    for _ in range(2):
        cs = [A[:, RSEL].sum(1) for A in (Xo[:, :, jc], Xi[:, :, jc], Mo, Mi)]
        lin = Xo[:, :, jc].max(1) < 3e4
        f = np.mean(((cs[0] - cs[1])/cs[0])[lin])/np.mean(((cs[2] - cs[3])/cs[2])[lin])
        Dd *= f
        Mi = model_ramp(k, ng, Dd)
    S[k] = dict(name=name, ca=ca, Xo=Xo, ro=resid(Xo), dr=resid(Xi) - resid(Xo), sig=sig, jc=jc, Dd=Dd,
                Mo=Mo, mo=resid(Mo), mdr=resid(Mi) - resid(Mo), n=(oot.sum(), deep.sum()), Xi=Xi, Mi=Mi,
                sigX=1.4826*np.median(np.abs(R[oot] - Xo), 0)*1.2533*np.sqrt(1/oot.sum() + 1/deep.sum()))
    ro, mo = resid(Xo)[:, :, jc], resid(Mo)
    log(f'\n{name}: {oot.sum()} out-of-transit, {deep.sum()} deep in-transit blocks; depth there {Dd*1e6:.0f} ppm (model matched to the data below 30 kDN; assumed {D0*p[deep].mean()*1e6:.0f})')
    for g in range(2, ng):
        for lab, sel in (('core (brightest row of each column)', 'core'), ('rows 11-19 summed', 'sum')):
            if sel == 'core':
                ib = np.argmax(Xo[g][:, jc], 0)
                dv, mv = ro[g][ib, np.arange(NC)], mo[g][ib, np.arange(NC)]
            else:
                dv, mv = ro[g][RSEL].sum(0), mo[g][RSEL].sum(0)
            pk = Xo[g][:, jc].max(0)
            for lo, hi in ((0, 3e4), (3e4, 4.5e4), (4.5e4, 5.5e4), (5.5e4, 1e9)):
                s = (pk >= lo) & (pk < hi)
                if s.sum():
                    log(f'  group {g+1}, {lab:36s} peak {lo/1e3:3.0f}-{min(hi, 99e3)/1e3:3.0f} kDN ({s.sum():2d} cols): '
                        f'data {np.median(dv[s]):+7.0f}  model {np.median(mv[s]):+7.0f}  model-data {np.median(mv[s]-dv[s]):+6.0f} DN')
    # transit difference, column sums: data vs model, in units of the depth x counts
    g = ng - 1
    dd, md, ss = S[k]['dr'][g][:, jc][RSEL].sum(0), S[k]['mdr'][g][RSEL].sum(0), np.sqrt((sig[g][:, jc][RSEL]**2).sum(0))
    log(f'  transit difference r(in)-r(out), group {ng}, rows 11-19 summed, median over columns: data {np.median(dd):+.0f} '
        f'+- {np.median(ss)/np.sqrt(NC)*1.25:.0f}, model {np.median(md):+.0f} DN; chi2/col of model vs data '
        f'{np.mean(((dd - md)/ss)**2):.2f}')
    # per row, by the level the column reaches at the end of the group (fill onset vs not)
    pk = Xo[g][:, jc].max(0)
    for lo, hi in ((3e4, 4.5e4), (4.5e4, 5.5e4), (5.5e4, 1e9)):
        s_ = (pk >= lo) & (pk < hi)
        if s_.sum() < 2:
            continue
        D_, M_, E_ = S[k]['dr'][g][:, jc][:, s_], S[k]['mdr'][g][:, s_], sig[g][:, jc][:, s_]
        log(f'  transit difference by row, group {ng}, columns peaking {lo/1e3:.0f}-{min(hi, 99e3)/1e3:.0f} kDN ({s_.sum()}): '
            'data | model | (model-data)/error, mean over columns')
        for r in range(12, 19):
            i = list(rows).index(r)
            e_ = np.sqrt((E_[i]**2).sum())/s_.sum()
            log(f'    row {r}: {D_[i].mean():+7.1f} | {M_[i].mean():+7.1f} | {(M_[i].mean() - D_[i].mean())/e_:+5.1f}')
        e_ = np.sqrt((E_[RSEL]**2).sum())/s_.sum()
        log(f'    rows 11-19: {D_[RSEL].sum(0).mean():+7.1f} | {M_[RSEL].sum(0).mean():+7.1f} | '
            f'{(M_[RSEL].sum(0).mean() - D_[RSEL].sum(0).mean())/e_:+5.1f}')

# ---------------------------------------------------------------- figures
cm = plt.get_cmap('RdBu_r')
from matplotlib.colors import SymLogNorm
fig, ax = plt.subplots(len(VIS), 4, figsize=(17, 3.2*len(VIS)), gridspec_kw=dict(width_ratios=[3.2, 1, 1, 1]))
for a, (k, s) in zip(ax, S.items()):
    g = s['ro'].shape[0] - 1
    V = 2000 if k == 'wasp39' else 1000
    ext = [s['ca'][0] - .5, s['ca'][-1] + .5, rows[0] - .5, rows[-1] + .5]
    V = 2e4
    nrm = SymLogNorm(linthresh=100, vmin=-V, vmax=V)
    im = a[0].imshow(s['ro'][g], origin='lower', aspect='auto', cmap=cm, norm=nrm, extent=ext)
    a[0].contour(s['ca'], rows, s['Xo'][g], levels=[5.5e4], colors='k', linewidths=0.8)
    a[0].axvspan(cols[0] - .5, cols[-1] + .5, fc='none', ec='0.3', ls='--')
    a[0].set_title(f"{s['name']}: data, group {g+1} minus line through groups 1-2 (DN)", fontsize=9)
    a[0].set_ylabel('row')
    e2 = [cols[0] - .5, cols[-1] + .5, rows[0] - .5, rows[-1] + .5]
    for b, M, t in ((a[1], s['ro'][g][:, s['jc']], 'data (patch)'), (a[2], s['mo'][g], 'model'),
                    (a[3], s['mo'][g] - s['ro'][g][:, s['jc']], 'model - data')):
        b.imshow(M, origin='lower', aspect='auto', cmap=cm, norm=nrm, extent=e2)
        b.contour(cols, rows, s['Xo'][g][:, s['jc']], levels=[5.5e4], colors='k', linewidths=0.8)
        b.set_title(t, fontsize=9)
        b.set_yticks([])
    fig.colorbar(im, ax=a.tolist(), fraction=0.015, pad=0.01, label='DN (linear within +-100)')
ax[-1][0].set_xlabel('column')
fig.suptitle('Alam et al. diagnostic on PRISM SUB512: last group minus the line through groups 1-2 '
             '(black contour: recorded 55 kDN, i.e. full; dashed box: modelled patch)', fontsize=10)
fig.savefig(DOC/f'alam_maps_{TAG}.png', dpi=130, bbox_inches='tight')

fig, ax = plt.subplots(len(VIS), 4, figsize=(17, 3.2*len(VIS)), gridspec_kw=dict(width_ratios=[3.2, 1, 1, 1]))
for a, (k, s) in zip(ax, S.items()):
    g = s['dr'].shape[0] - 1
    V = np.percentile(np.abs(s['dr'][g][:, s['jc']]), 98)
    nrm = SymLogNorm(linthresh=4*np.median(s['sig'][g]), vmin=-V, vmax=V)
    ext = [s['ca'][0] - .5, s['ca'][-1] + .5, rows[0] - .5, rows[-1] + .5]
    im = a[0].imshow(s['dr'][g], origin='lower', aspect='auto', cmap=cm, norm=nrm, extent=ext)
    a[0].axvspan(cols[0] - .5, cols[-1] + .5, fc='none', ec='0.3', ls='--')
    a[0].set_title(f"{s['name']}: residual in transit minus out (depth {s['Dd']*1e6:.0f} ppm), group {g+1} (DN)", fontsize=9)
    a[0].set_ylabel('row')
    e2 = [cols[0] - .5, cols[-1] + .5, rows[0] - .5, rows[-1] + .5]
    for b, M, t in ((a[1], s['dr'][g][:, s['jc']], 'data (patch)'), (a[2], s['mdr'][g], 'model'),
                    (a[3], (s['mdr'][g] - s['dr'][g][:, s['jc']])/s['sig'][g][:, s['jc']], '(model - data)/error')):
        im2 = b.imshow(M, origin='lower', aspect='auto', cmap=cm, extent=e2,
                       **({'norm': nrm} if 'error' not in t else {'vmin': -4, 'vmax': 4}))
        b.set_title(t, fontsize=9)
        b.set_yticks([])
    fig.colorbar(im, ax=a[:3].tolist(), fraction=0.02, pad=0.01, label='DN (linear within 4 errors)')
    fig.colorbar(im2, ax=a[3], fraction=0.08, pad=0.02, label='errors')
ax[-1][0].set_xlabel('column')
fig.suptitle('Alam et al. slope-difference analogue: change of the residual between transit and out of transit '
             '(last panel: model minus data in units of the error)', fontsize=10)
fig.savefig(DOC/f'alam_transit_{TAG}.png', dpi=130, bbox_inches='tight')
(OUT/f'alam_maps_{TAG}.txt').write_text('\n'.join(lines) + '\n')
# patch arrays for follow-up diagnostics (fill-onset shape)
np.savez(OUT/f'alam_maps_{TAG}.npz', rows=rows, cols=cols, visits=np.array(list(S)),
         **{f'{k}_{q}': (S[k][q][:, :, S[k]['jc']] if q in ('Xo', 'dr', 'sig', 'ro', 'Xi', 'sigX') else S[k][q])
            for k in S for q in ('Xo', 'dr', 'sig', 'ro', 'Mo', 'mo', 'mdr', 'Xi', 'Mi', 'sigX')},
         **{f'{k}_Dd': S[k]['Dd'] for k in S})
