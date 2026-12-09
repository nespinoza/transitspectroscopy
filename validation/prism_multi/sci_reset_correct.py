"""Does the reset level of the rows, measured where there is no light, fix group 1's transit depth?

Intuition. A reset level that is higher or lower in transit than outside it adds to group 1 only, so group 1's
depth differs from group 2's by -Delta/G1: most in the faint columns, little in the bright ones. The columns with
no or little light measure the reset level of each row in time (sci_reset_level.py). If that is what group 1
carries, subtracting it from every read of the row, in every lit column, removes the difference.

For the lit columns whose rows 11-19 stay at 1-30 kDN at group 2 (lamp-linearised, as group1_offset.py), from the
full-frame block means of prism_fetch_full.py (the pipeline's quantity: raw - superbias - background-row median):
dd = depth(group 1) - depth(group 2) per column, and the fit across columns dd = c - D b/G1 (b: an offset common
to the columns, DN per column; c: a response difference, ppm). Corrections: the reset level of each row from the
faint and unlit bands (light taken out), per block or smoothed in time; from the unlit bands only; only its
transit-shaped part. The static level (out-of-transit mean) is left in, so only the change in time is corrected.
  python prism_multi/sci_reset_correct.py <label> [<label> ...]     (from validation/; after sci_reset_level.py)
Output: runs/prism_multi/full/sci_reset_correct.txt, prism_multi/doc/pixel/sci_reset_correct.png
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

D = Path('runs/prism_multi/full')
DOC = Path('prism_multi/doc/pixel')
TR = np.r_[11:20]
HOT = [125, 130, 257]
E = np.load('runs/prism_multi/brainstorm/lamp_own_curve.npy')
SC_L = 6e4
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def amp(y, T, p):
    """Amplitude of -p in y (n, m) with a quadratic in time; error from the residual scatter (pixel_transit_cut)."""
    t = (T - T.mean())/np.ptp(T)
    A = np.stack([np.ones_like(t), t, t**2, -p], 1)
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ c
    s = 1.4826*np.median(np.abs(r - np.median(r, 0)), 0)
    return c[3], s*np.sqrt(np.linalg.inv(A.T @ A)[3, 3])


def runmean(M, h):
    """NaN-aware running mean over +-h blocks."""
    out = np.full_like(M, np.nan)
    for i in range(len(M)):
        out[i] = np.nanmean(M[max(i - h, 0):i + h + 1], 0)
    return out


fig, axs = plt.subplots(1, len(sys.argv[1:]), figsize=(6.5*len(sys.argv[1:]), 4.6), squeeze=False)
need, summ = {}, []
for LAB, ax in zip(sys.argv[1:], axs[0]):
    z = np.load(D/f'reset_rows_{LAB}.npz')
    T, p, goodb = z['T'], z['p'], z['goodb']
    parts = sorted(glob.glob(str(D/f'full_{LAB}_*-seg*.npz')))
    Y = []
    for f in parts:
        q = np.load(f)
        Y.append(q['blk'][:, :2][:, :, TR] - q['bgblk'][:, :2][:, :, None, :])
    Y = np.concatenate(Y).astype(float)                      # (blocks, 2, 9, 512)
    oot = (p == 0) & goodb
    pk = np.median(Y[oot], 0).max(1)
    cols = np.arange(Y.shape[-1])
    ok = (pk[1] < 3e4) & (pk[0] > 1e3) & ~np.isin(cols, HOT)
    Xa = Y[..., ok]
    m = goodb

    afit = [np.nan]

    def depths(beta, static=False):
        X = Xa - beta[:, None, :, None]
        u = X/SC_L
        Yl = (u + sum(c*u**(n + 2) for n, c in enumerate(E)))*SC_L
        G = np.diff(Yl, axis=1, prepend=0).sum(2)            # (blocks, 2, cols)
        if static:
            # each column's static offset out of transit, b_col = G1 - a G2 (a common to the columns), taken out of
            # group 1, so that only changes in time are left to dilute its depth
            g1, g2 = np.median(G[oot, 0], 0), np.median(G[oot, 1], 0)
            (a_, b0), *_ = np.linalg.lstsq(np.stack([g2, np.ones_like(g2)], 1), g1, rcond=None)
            G[:, 0] -= (g1 - a_*g2)[None]
            afit[0] = a_
        d = [amp(G[m, g]/np.median(G[oot, g], 0), T[m], p[m]) for g in range(2)]
        return d, np.median(G[oot, 0], 0)

    def centred(B):
        B = B[:, TR] - np.nanmean(B[oot][:, TR], 0)
        return np.nan_to_num(B)

    bf, bu = z['beta_faint'], z['beta_unlit']
    var = [('none', np.zeros((len(T), len(TR)))),
           ('faint+unlit rows, per block', centred(bf)),
           ('faint+unlit rows, +-5-block mean', centred(runmean(bf, 5))),
           ('faint+unlit rows, +-25-block mean', centred(runmean(bf, 25))),
           ('unlit rows only, +-5-block mean', centred(runmean(bu, 5))),
           ('faint+unlit rows, transit part only', np.outer(p, z['A_rows'][TR])),
           ('static offsets out', np.zeros((len(T), len(TR))), True),
           ('static out + faint+unlit rows, +-5', centred(runmean(bf, 5)), True)]
    log(f'\n{LAB}: {ok.sum()} lit columns at 1-30 kDN (of {len(cols)}), {m.sum()} blocks')
    res = {}
    for name, beta, *st in var:
        d, G1 = depths(beta, bool(st and st[0]))
        dd, sd = d[0][0] - d[1][0], np.hypot(d[0][1], d[1][1])
        w = 1/sd**2
        Dp = np.median(d[1][0])
        Bm = np.stack([np.ones_like(G1), -Dp/G1], 1)
        cb, *_ = np.linalg.lstsq(Bm*np.sqrt(w)[:, None], dd*np.sqrt(w), rcond=None)
        ecb = np.sqrt(np.diag(np.linalg.inv((Bm*w[:, None]).T @ Bm)))
        fa, br = G1 < 1e4, G1 >= 1.5e4
        res[name] = (dd, sd, G1, cb, Dp, ecb, np.sum(w*dd)/w.sum(), 1/np.sqrt(w.sum()))
        log(f'  {name:36s}: dd weighted {np.sum(w*dd)/w.sum()*1e6:+5.0f} +- {1e6/np.sqrt(w.sum()):.0f} ppm; faint '
            f'(G1 < 1e4, {fa.sum()}) {np.sum((w*dd)[fa])/w[fa].sum()*1e6:+5.0f} +- {1e6/np.sqrt(w[fa].sum()):.0f}; '
            f'bright (G1 >= 1.5e4, {br.sum()}) {np.sum((w*dd)[br])/max(w[br].sum(), 1e-30)*1e6:+5.0f} +- '
            f'{1e6/np.sqrt(max(w[br].sum(), 1e-30)):.0f}; fit: b {cb[1]:+5.0f} +- {ecb[1]:.0f} DN per column '
            f'(D b = {Dp*cb[1]:+.2f} +- {Dp*ecb[1]:.2f}), c {cb[0]*1e6:+4.0f} +- {ecb[0]*1e6:.0f} ppm; '
            f'group-2 depth {Dp*1e6:.0f} ppm')
    r0, r1 = res['static offsets out'], res['static out + faint+unlit rows, +-5']
    need[LAB] = (r0[4]*r0[3][1], r0[4]*r0[5][1])
    summ.append((LAB, need[LAB], tuple(z['A_faint']), r0[3][1], r0[5][1], r1[3][1], r1[5][1], r0[6], r1[6], r0[7],
                 r0[3][0], r1[3][0], r0[5][0], res['none'][6], afit[0], r1[4]))
    # figure: dd against G1, binned, before and after
    for name, c, mk in [('none', '0.5', 'o'), ('static offsets out', 'C1', 'D'),
                        ('static out + faint+unlit rows, +-5', 'C0', 's')]:
        dd, sd, G1, cb, Dp = res[name][:5]
        w = 1/sd**2
        edges = np.geomspace(G1.min(), G1.max()*1.0001, 9)
        idx = np.digitize(G1, edges) - 1
        xb, yb, eb = [], [], []
        for j in range(len(edges) - 1):
            s = idx == j
            if s.sum() >= 3:
                xb.append(np.exp(np.mean(np.log(G1[s]))))
                yb.append(np.sum((w*dd)[s])/w[s].sum()*1e6)
                eb.append(1e6/np.sqrt(w[s].sum()))
        ax.errorbar(xb, yb, eb, fmt=mk, c=c, ms=4, capsize=2, label=f'{name}: b = {cb[1]:+.0f} DN')
        gg = np.geomspace(G1.min(), G1.max(), 100)
        ax.plot(gg, (cb[0] - Dp*cb[1]/gg)*1e6, c=c, lw=1)
    ax.axhline(0, c='k', lw=0.6)
    ax.set_xscale('log')
    ax.set_xlabel('group-1 counts of the column, out of transit (DN, rows 11-19)')
    ax.set_ylabel('depth(group 1) - depth(group 2) (ppm)')
    ax.set_title(f'{LAB}: before and after subtracting the rows\' reset level', fontsize=10)
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(DOC/'sci_reset_correct.png', dpi=130)
old = json.loads((D/'needed.json').read_text()) if (D/'needed.json').exists() else {}
old.update(need)
(D/'needed.json').write_text(json.dumps(old, indent=1))

log('\nSummary (DN per column for offsets, ppm for depths), with the static offset of each column taken out of '
    'group 1. needed: change of group 1\'s offset in transit that its depth asks for (D b); measured: change of the '
    'rows\' reset level in transit, faint+unlit bands (white, red errors); b and dd before -> after the reset '
    'correction (+-5-block mean); c: response term before -> after; dd with nothing done for reference')
for (lab, nd, A, b0, eb0, b1, eb1, d0, d1, ed, c0, c1, ec, dn, a_, Dp) in summ:
    log(f'  {lab:20s} needed {nd[0]:+5.2f} +- {nd[1]:.2f}; measured {A[0]:+5.2f} +- {A[1]:.2f} +- {A[2]:.2f}; '
        f'b {b0:+5.0f} -> {b1:+5.0f} +- {eb1:.0f}; dd {d0*1e6:+5.0f} -> {d1*1e6:+5.0f} +- {ed*1e6:.0f} (none '
        f'{dn*1e6:+5.0f}); c {c0*1e6:+5.0f} -> {c1*1e6:+5.0f} +- {ec*1e6:.0f}')
log('\nResponse term c against group 1\'s factor a = G1/G2 (out of transit, common to the columns): a timing factor '
    'leaves the depth alone (c = 0); a deficit that grows with the light, a = 1 - k F, makes group 1\'s depth '
    'shallower by the same fraction (c = D (a - 1)).')
x0 = x1 = 0.
for (lab, nd, A, b0, eb0, b1, eb1, d0, d1, ed, c0, c1, ec, dn, a_, Dp) in summ:
    cp = Dp*(a_ - 1)
    x0 += (c1/ec)**2
    x1 += ((c1 - cp)/ec)**2
    log(f'  {lab:20s} a {a_:.4f}: c {c1*1e6:+5.0f} +- {ec*1e6:.0f} ppm; D (a - 1) = {cp*1e6:+5.0f} ppm')
log(f'  chi2 over {len(summ)} visits: timing (c = 0) {x0:.1f}; light-dependent deficit (c = D (a - 1)) {x1:.1f}')
(D/'sci_reset_correct.txt').write_text('\n'.join(lines) + '\n')

# measured against needed
fig, ax = plt.subplots(figsize=(5.2, 4.8))
for i, (lab, nd, A, *_) in enumerate(summ):
    ax.errorbar(nd[0], A[0], xerr=nd[1], yerr=np.hypot(A[1], A[2]) if np.isfinite(A[2]) else A[1], fmt='o', ms=5,
                c=f'C{i}', capsize=2, label=lab)
lim = max(3.5, max(abs(v) for s_ in summ for v in (s_[1][0], s_[2][0])) + 1)
ax.plot([-lim, lim], [-lim, lim], c='k', lw=0.8, ls='--', label='measured = needed')
ax.axhline(0, c='0.7', lw=0.6)
ax.axvline(0, c='0.7', lw=0.6)
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_xlabel("needed by group 1's depth (DN per column, lit columns)")
ax.set_ylabel('measured where there is no light (DN per column)')
ax.set_title('change of the reset level in transit', fontsize=10)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(DOC/'sci_reset_needed.png', dpi=130)
