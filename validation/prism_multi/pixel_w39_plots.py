"""WASP-39 in and out of transit with a per-pixel fit: observed against linear counts for the brightest pixel and
its neighbours, ramp residuals per group, and the in-minus-out difference (what the depth uses). Only WASP-39's
light is fitted (separately in and out of transit); all shared parameters are fixed.
  python prism_multi/pixel_w39_plots.py wall_<tag>     from validation/
Output: prism_multi/doc/pixel/wasp39_in_out_<tag>.pdf, numbers in runs/prism_multi/pixel/w39_inout_<tag>.txt
"""
import sys
from pathlib import Path

import numpy as np

TAGARG = sys.argv[1]
src = open(Path(__file__).resolve().parent/'pixel_plots.py').read()
sys.argv = ['pixel_plots.py', TAGARG]
exec(src[:src.index('# 1. observed against linear')])
import json  # noqa: E402

lines = []


def say(s):
    lines.append(s)
    print(s, flush=True)


rW, tW, first, _, _, _ = C.load_blocks(C.VISITS['wasp39'], 'runs/prism_multi/means')
keep = first >= 1000
T0 = json.load(open('runs/wasp39/juliet/white_prism.json'))['t0'] - 2400000.5
tW = tW[keep]
ci = np.searchsorted(np.arange(16, 336), cols)
blk_in = rW[keep][np.abs(tW - T0) < 0.035][:, :, :, ci]
blk_out = rW[keep][np.abs(tW - T0) > 0.09][:, :, :, ci]
Min = np.median(blk_in, axis=0)
# noise of a median ramp: 1.2533 x scatter between blocks / sqrt(number of blocks)
noise_in = 1.2533*1.4826*np.median(np.abs(blk_in - Min[None]), axis=0)/np.sqrt(len(blk_in))
noise_out = 1.2533*1.4826*np.median(np.abs(blk_out - np.median(blk_out, axis=0)[None]), axis=0)/np.sqrt(len(blk_out))
del blk_in, blk_out
nin = int((np.abs(tW - T0) < 0.035).sum())
del rW
for rr, cc in C.HOT:
    if rr in rows and cc in cols:
        i, j = list(rows).index(rr), list(cols).index(cc)
        Min[:, i, j] = 0.5*(Min[:, i, j - 1] + Min[:, i, j + 1])
Mout = V['wasp39']
tk5 = jnp.arange(1., 6.).at[0].add(tau)


def fit_light(M, start):
    LX = jnp.asarray(lin_np(M))
    f_ = jax.jit(jax.value_and_grad(lambda l: jnp.sum((jnp.sqrt(1 + ((LX - model_t(jnp.exp(l), tk5)[0])/SIG)**2) - 1)*ins[None])))
    v = np.log(start).ravel()
    for _ in range(4):
        r_ = minimize(lambda w: tuple(np.asarray(a, float).ravel() if a.ndim else float(a) for a in f_(jnp.asarray(w.reshape(NR, NC)))),
                      v, jac=True, method='L-BFGS-B', options=dict(maxiter=5000))
        v = r_.x
    return np.exp(v.reshape(NR, NC)), r_.fun/(5*float(ins.sum()))


lam_o, lo_ = fit_light(Mout, LAM['wasp39'])
lam_i, li_ = fit_light(Min, LAM['wasp39']*0.98)
say(f'light fits, loss per value: out of transit {lo_:.1f}, in transit {li_:.1f} ({nin} blocks in transit)')
Xo = recorded(np.asarray(model_t(jnp.asarray(lam_o), tk5)[0]))
Xi = recorded(np.asarray(model_t(jnp.asarray(lam_i), tk5)[0]))
fitm = (cols >= C0) & (cols < C1)
lm = np.where(fitm[None, :]*(np.abs(rows - 15) <= 3)[:, None], lam_o, 0.)
ir, ic = np.unravel_index(np.argmax(lm), lm.shape)
rs = np.abs(rows - 15) <= 5
dep = 1 - lam_i/lam_o
cdep = 1 - lam_i[rs].sum(0)/lam_o[rs].sum(0)
say(f'brightest pixel row {rows[ir]}, column {cols[ic]}; light ratio in/out per pixel at the 3x3: ' + ' '.join(f'{100*dep[ir + a, ic + b]:.2f}%' for a in (1, 0, -1) for b in (-1, 0, 1)))
say(f'column depth from the fitted light (1 - sum lambda_in / sum lambda_out, rows 10-20), columns {cols[ic] - 1}-{cols[ic] + 1}: ' + ' '.join(f'{1e6*cdep[ic + b]:.0f}' for b in (-1, 0, 1)) + ' ppm')
tk = np.arange(1., 6.)
tk[0] += tau
with PdfPages(DOC/f'wasp39_in_out_{TAGARG}.pdf') as pdf:
    for lab, M, lam, X in (('out of transit', Mout, lam_o, Xo), ('in transit', Min, lam_i, Xi)):
        tf = jnp.linspace(0.05, 5., 80)
        Sf, Qf = model_t(jnp.asarray(lam), tf)
        Xf, Qf = recorded(np.asarray(Sf)), np.asarray(Qf)
        Qk = lam[None]*tk[:, None, None]
        fig, ax = plt.subplots(3, 3, figsize=(10.5, 9.2))
        for a_i, dr in enumerate((1, 0, -1)):
            for a_j, dc in enumerate((-1, 0, 1)):
                a = ax[a_i, a_j]
                i, j = ir + dr, ic + dc
                top = max(Qk[:, i, j].max(), M[:, i, j].max())*1.08
                a.plot([0, top/1e3], [0, top/1e3], color=INK2, lw=0.9, ls=':', label='linear')
                a.plot(Qf[:, i, j]/1e3, Xf[:, i, j]/1e3, color=BLUE, lw=1.8, label='model')
                a.plot(Qk[:, i, j]/1e3, M[:, i, j]/1e3, 'o', ms=4.5, color='#22211f', label='observed')
                a.set_xlim(0, top/1e3)
                a.set_ylim(0, top/1e3*1.02)
                a.set_title(f'row {rows[i]}, col {cols[j]}' + ('  (brightest)' if dr == 0 and dc == 0 else ''))
                if a_i == 2:
                    a.set_xlabel('linear counts (kDN)')
                if a_j == 0:
                    a.set_ylabel('observed counts (kDN)')
                if dr == 0 and dc == 0:
                    a.legend(loc='upper left', fontsize=8)
        fig.suptitle(f'WASP-39, {lab}: model {TAGARG}', x=0.02, ha='left', fontsize=12)
        fig.tight_layout()
        pdf.savefig(fig, dpi=120)
        plt.close(fig)
    # residuals per group
    fig, ax = plt.subplots(3, 3, figsize=(10.5, 9.2), sharex=True)
    for a_i, dr in enumerate((1, 0, -1)):
        for a_j, dc in enumerate((-1, 0, 1)):
            a = ax[a_i, a_j]
            i, j = ir + dr, ic + dc
            ro, ri = Mout[:, i, j] - Xo[:, i, j], Min[:, i, j] - Xi[:, i, j]
            a.plot(np.arange(1, 6), ro, 'o-', color=BLUE, lw=1.6, label='out of transit')
            a.plot(np.arange(1, 6), ri, 's--', color=ORANGE, lw=1.6, label='in transit')
            a.axhline(0, color=INK2, lw=0.8)
            a.set_title(f'row {rows[i]}, col {cols[j]}' + ('  (brightest)' if dr == 0 and dc == 0 else ''))
            if a_i == 2:
                a.set_xlabel('group')
            if a_j == 0:
                a.set_ylabel('data minus model (DN)')
            if dr == 0 and dc == 0:
                a.legend(fontsize=8)
            say(f'  residual row {rows[i]} col {cols[j]}: out ' + ' '.join(f'{v:+6.0f}' for v in ro) + ' | in ' + ' '.join(f'{v:+6.0f}' for v in ri) + ' | in minus out ' + ' '.join(f'{v:+6.0f}' for v in ri - ro))
    fig.suptitle('WASP-39 ramp residuals (data minus model) per group', x=0.02, ha='left', fontsize=12)
    fig.tight_layout()
    pdf.savefig(fig, dpi=120)
    fig.savefig(DOC/f'wasp39_residuals_{TAGARG}.png', dpi=120)
    plt.close(fig)
    # counts per group: data and model, with data minus model below
    g5 = np.arange(1, 6)
    fig = plt.figure(figsize=(10.5, 11.5))
    outer = fig.add_gridspec(3, 3, hspace=0.32, wspace=0.28)
    for a_i, dr in enumerate((1, 0, -1)):
        for a_j, dc in enumerate((-1, 0, 1)):
            i, j = ir + dr, ic + dc
            sub = outer[a_i, a_j].subgridspec(2, 1, height_ratios=(2.2, 1), hspace=0.06)
            a, b = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
            for lab_, M_, X_, col_, mk in (('out of transit', Mout, Xo, BLUE, 'o'), ('in transit', Min, Xi, ORANGE, 's')):
                a.plot(g5, X_[:, i, j]/1e3, '-', color=col_, lw=1.5, label=f'model, {lab_}')
                a.plot(g5, M_[:, i, j]/1e3, mk, color=col_, ms=5, mfc='none' if mk == 's' else col_, label=f'data, {lab_}')
                b.plot(g5, (M_[:, i, j] - X_[:, i, j])/1e3, mk + '-', color=col_, lw=1.2, ms=4, mfc='none' if mk == 's' else col_)
            b.axhline(0, color=INK2, lw=0.8)
            a.set_title(f'row {rows[i]}, col {cols[j]}' + ('  (brightest)' if dr == 0 and dc == 0 else ''), fontsize=10)
            a.set_xticks(g5)
            a.set_xticklabels([])
            b.set_xticks(g5)
            if a_j == 0:
                a.set_ylabel('counts (kDN)')
                b.set_ylabel('data - model\n(kDN)')
            if a_i == 2:
                b.set_xlabel('group')
            if dr == 0 and dc == 0:
                a.legend(fontsize=7, loc='lower right')
    fig.suptitle(f'WASP-39 counts per group, data and model ({TAGARG})', x=0.02, ha='left', fontsize=12)
    pdf.savefig(fig, dpi=120)
    fig.savefig(DOC/f'wasp39_ramps_{TAGARG}.png', dpi=120, bbox_inches='tight')
    plt.close(fig)
    # what the depth uses: in minus out, data and model
    fig, ax = plt.subplots(3, 3, figsize=(10.5, 9.2), sharex=True)
    for a_i, dr in enumerate((1, 0, -1)):
        for a_j, dc in enumerate((-1, 0, 1)):
            a = ax[a_i, a_j]
            i, j = ir + dr, ic + dc
            a.plot(np.arange(1, 6), Mout[:, i, j] - Min[:, i, j], 'o-', color='#22211f', lw=1.6, label='data: out minus in')
            a.plot(np.arange(1, 6), Xo[:, i, j] - Xi[:, i, j], 's--', color=BLUE, lw=1.6, label='model: out minus in')
            a.axhline(0, color=INK2, lw=0.8)
            a.set_title(f'row {rows[i]}, col {cols[j]}' + ('  (brightest)' if dr == 0 and dc == 0 else ''))
            if a_i == 2:
                a.set_xlabel('group')
            if a_j == 0:
                a.set_ylabel('counts (DN)')
            if dr == 0 and dc == 0:
                a.legend(fontsize=8)
    fig.suptitle('WASP-39: counts lost during the transit, per group (what the depth sees)', x=0.02, ha='left', fontsize=12)
    fig.tight_layout()
    pdf.savefig(fig, dpi=120)
    fig.savefig(DOC/f'wasp39_inout_diff_{TAGARG}.png', dpi=120)
    plt.close(fig)
Ro, Ri = Mout - Xo, Min - Xi
ok_ = inside[None] & np.ones((5, 1, 1), bool) & (Mout < 5.3e4) & (np.r_[np.zeros((1, NR, NC)), Mout[:-1]] < 5.3e4)
for lab, sel in (('all pixels, groups before filling', ok_), ('rows 13-17', ok_ & (np.abs(rows - 15) <= 2)[None, :, None]), ('rows 10-12, 18-20', ok_ & (np.abs(rows - 15) >= 3)[None, :, None] & (np.abs(rows - 15) <= 5)[None, :, None])):
    zo, zi = Ro[sel]/noise_out[sel], Ri[sel]/noise_in[sel]
    say(f'{lab}: median |residual| out {np.median(np.abs(Ro[sel])):.0f} DN = {np.median(np.abs(zo)):.1f} x noise ({np.median(noise_out[sel]):.1f} DN); in {np.median(np.abs(Ri[sel])):.0f} DN = {np.median(np.abs(zi)):.1f} x noise ({np.median(noise_in[sel]):.1f} DN); r(in, out) {np.corrcoef(Ro[sel], Ri[sel])[0, 1]:+.3f}; in minus out: median |.| {np.median(np.abs(Ri[sel] - Ro[sel])):.0f} DN = {np.median(np.abs(Ri[sel] - Ro[sel])/np.hypot(noise_in[sel], noise_out[sel])):.1f} x noise')
for g_ in range(5):
    sel = ok_[g_] & (np.abs(rows - 15) <= 2)[:, None]
    say(f'  group {g_ + 1}, rows 13-17: median |out residual| {np.median(np.abs(Ro[g_][sel])):.0f} DN, {np.median(np.abs(Ro[g_][sel]/noise_out[g_][sel])):.1f} x noise; r(in, out) {np.corrcoef(Ro[g_][sel], Ri[g_][sel])[0, 1]:+.3f}')
(OUT/f'w39_inout_{TAGARG}.txt').write_text('\n'.join(lines) + '\n')
