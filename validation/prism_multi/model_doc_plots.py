"""Figures for the model explainer (doc/model_explainer): three treatments of the held-out ramps.

For WASP-39 (out of transit) and TRAPPIST-1 o013, never trained, the recorded counts are compared with
  physical   the forward model of pixel_phys.py (run <tag>): light per pixel, charge sharing, the wall,
             spill, lamp response, inter-pixel capacitance, offsets; predicts every group
  CRDS       what calwebb_detector1 does: a group is flagged when raw counts (data + superbias) reach the
             CRDS saturation level (pixel only, not grown to the neighbours, so pixels next to a full one
             keep their groups), the CRDS SUB512 polynomial linearises the rest, a straight line is fitted
  lamp       the same flags and line fit, but the linearity measured on the in-flight lamp ramps: the
             shared lamp curve plus each pixel's own second and third powers (lamp_pixel_curves.npz)
For the two pipeline treatments the line through the kept groups is mapped back to recorded counts
(solid); beyond the flagged group it is extrapolated with the same curve, clamped at the saturation
level (dashed): what the non-linearity alone predicts if nothing else happened.
Linear counts on the x axis are those of the physical model (fitted light x time) for every treatment.
  python prism_multi/model_doc_plots.py [wasp39 tag] [trappist tag]   (default D1 t1D1; from validation/)
Output: prism_multi/doc/model_explainer/fig_*.png and runs/prism_multi/pixel/model_doc_stats.txt
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
from astropy.io import fits

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import SymLogNorm  # noqa: E402

sys.path.insert(0, 'prism_multi')
import prism_colsum_lc as C  # noqa: E402

TAGS = {'wasp39': sys.argv[1] if len(sys.argv) > 1 else 'D1',
        'trappist1new': sys.argv[2] if len(sys.argv) > 2 else 't1D1'}
NAME = {'wasp39': 'WASP-39 (held out)', 'trappist1new': 'TRAPPIST-1 o013 (never trained)'}
BIASF = {'wasp39': 'jwst_nirspec_superbias_0299.fits', 'trappist1new': 'jwst_nirspec_superbias_0546.fits'}
OUT = Path('runs/prism_multi/pixel')
FIG = Path('prism_multi/doc/model_explainer')
FIG.mkdir(parents=True, exist_ok=True)
REFS = Path.home()/'crds_cache/references/jwst/nirspec'
SATF, LINF = 'jwst_nirspec_saturation_0028.fits', 'jwst_nirspec_linearity_0024.fits'
LAMPDIR = Path('runs/prism_multi/brainstorm')
SIG, NINT, SC_L = 3., 200, 6e4
INK = '#222222'
TR = ('physical', 'CRDS', 'lamp')
COL = {'physical': '#0072B2', 'CRDS': '#D55E00', 'lamp': '#009E73'}
LS = {'physical': '-', 'CRDS': '--', 'lamp': '-.'}
LAB = {'physical': 'physical model', 'CRDS': 'CRDS linearity + line fit',
       'lamp': 'lamp linearity (per pixel) + line fit'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '0.35', 'xtick.color': '0.3', 'ytick.color': '0.3'})


def first_group(tag, z):
    if 'test_fg' in z.files:
        return float(z['test_fg'])
    for ln in open(OUT/f'phys_{tag}.log'):
        if 'held-out' in ln and 'first group' in ln:
            return float(ln.rsplit('first group ', 1)[1].split()[0])
    return 1.


def gains(A):
    return np.diff(np.concatenate([np.zeros_like(A[:1]), A]), axis=0)


def treat(visit, tag):
    z = np.load(OUT/f'phys_{tag}.npz')
    X, S = z['test_recorded'].astype(float), z['test_model'].astype(float)
    rows, cols = np.asarray(z['rows']), np.asarray(z['cols'])
    ng = X.shape[0]
    bias = fits.getdata(REFS/BIASF[visit], 'SCI').astype(float)[np.ix_(rows, cols)]
    sat = fits.getdata(REFS/SATF, 'SCI').astype(float)[np.ix_(64 + rows, 1024 + cols)]
    lin = fits.getdata(REFS/LINF, 'COEFFS').astype(float)[:, 64 + rows][:, :, 1024 + cols]
    E = np.load(LAMPDIR/'lamp_own_curve.npy')
    lp = np.load(LAMPDIR/'lamp_pixel_curves.npz')
    PA, PB = (np.nan_to_num(lp[k][np.ix_(rows, cols)]) for k in ('a', 'b'))

    def curve(kind):
        if kind == 'CRDS':
            dl = [k*c for k, c in enumerate(lin)][1:]
            return (lambda x: sum(c*x**k for k, c in enumerate(lin)),
                    lambda x: sum(c*x**k for k, c in enumerate(dl)))

        def f(x):
            u = x/SC_L
            return (u + sum(c*u**(n + 2) for n, c in enumerate(E)) + PA*u**2 + PB*u**3)*SC_L

        def d(x):
            u = x/SC_L
            return 1 + sum(c*(n + 2)*u**(n + 1) for n, c in enumerate(E)) + 2*PA*u + 3*PB*u**2
        return f, d

    top = sat - bias                                   # saturation level in counts above reset
    hit = np.maximum.accumulate(X >= top[None], axis=0)
    keep = ~hit
    g = np.arange(1, ng + 1, dtype=float)[:, None, None]
    out = {'physical': (S, np.ones_like(keep), S)}
    for kind in ('CRDS', 'lamp'):
        f, d = curve(kind)
        Y = f(np.minimum(X, top[None]))
        w = keep.astype(float)
        n = w.sum(0)
        gm = (w*g).sum(0)/np.maximum(n, 1)
        ym = (w*Y).sum(0)/np.maximum(n, 1)
        sl = (w*(g - gm)*(Y - ym)).sum(0)/np.maximum((w*(g - gm)**2).sum(0), 1e-9)
        ic = ym - sl*gm
        one = n == 1
        sl = np.where(one, (w*Y).sum(0), sl)
        ic = np.where(one, 0., ic)
        L = ic[None] + sl[None]*g
        Lmax = f(top)[None]*np.ones_like(L)
        y = np.minimum(L, Lmax)
        x = np.array(np.minimum(y, top[None]), float)            # invert the curve (Newton)
        for _ in range(40):
            x = np.clip(x - (f(x) - y)/d(x), 0., top[None])
        x = np.where(L >= Lmax, top[None], x)
        x = np.where(n[None] > 0, x, np.nan)
        out[kind] = (np.where(keep, x, np.nan), keep, x)
    light = z['test_light'].astype(float)
    tk = np.arange(1., ng + 1.) - 1 + first_group(tag, z)
    return dict(X=X, rows=rows, cols=cols, out=out, keep=keep, lin=light[None]*tk[:, None, None],
                tk=tk, light=light, ng=ng)


def classes(X):
    """Classes of pixel-groups by the recorded counts of the group (as pixel_phys.py); X (groups, rows, cols)
    or a single image."""
    ax_ = (X.ndim - 2, X.ndim - 1)
    pk = np.maximum.reduce([np.roll(X, s_, axis=a) for s_ in (1, -1) for a in ax_])
    nf = pk > 53e3
    return (('quiet, 1-5 kDN', (X > 1e3) & (X < 5e3) & ~nf), ('5-20 kDN', (X >= 5e3) & (X < 2e4) & ~nf),
            ('20-40 kDN', (X >= 2e4) & (X < 4e4) & ~nf), ('40-53 kDN', (X >= 4e4) & (X < 5.3e4) & ~nf),
            ('next to a full pixel', (X < 4e4) & nf), ('full, > 53 kDN', X >= 5.3e4))


def pick(D):
    """Six pixels near saturation in the core rows: the brightest, its neighbours above and below, the
    brightest pixel of 40-53 kDN and of 20-40 kDN not next to a full one, and the brightest pixel next to a
    full one elsewhere in the row band."""
    X, rows = D['X'], D['rows']
    R = X[-1]
    core = (np.abs(rows - 15) <= 3)[:, None] & np.ones_like(R, bool)
    core[:, :2] = core[:, -2:] = False
    sel = []

    def add(mask, label, key=R):
        m = mask & core
        for p in sel:
            m[p[0], p[1]] = False
        if m.any():
            i, j = np.unravel_index(np.argmax(np.where(m, key, -np.inf)), R.shape)
            sel.append((int(i), int(j), label))
    add(np.ones_like(R, bool), 'brightest')
    i0, j0 = sel[0][:2]
    for di, lab in ((-1, 'below the brightest'), (1, 'above the brightest')):
        m = np.zeros_like(R, bool)
        m[i0 + di, j0] = True
        add(m, lab)
    cl = dict(classes(X[-1]))
    add(cl['40-53 kDN'], '40-53 kDN')
    add(cl['20-40 kDN'], '20-40 kDN')
    add(cl['next to a full pixel'], 'next to a full pixel')
    while len(sel) < 6:
        add(cl['full, > 53 kDN'] | cl['next to a full pixel'], 'near saturation')
    return sel


def stats(D):
    X, out = D['X'], D['out']
    g_ = np.maximum(gains(X), 0.)
    sgm = np.sqrt(SIG**2 + 0.5*np.pi/NINT*(g_/C.GAIN + 2*C.READ_NOISE**2))
    rows = []
    for lab, sel in classes(X):
        r = [lab]
        for t in TR + ('physical, CRDS groups',):
            M = out['CRDS'][0]*0 + out['physical'][0] if t.endswith('groups') else out[t][0]
            e = np.abs(gains(M) - gains(X))
            ok = sel & np.isfinite(e)
            r.append((np.median(e[ok]), np.median((e/sgm)[ok]), ok.sum()) if ok.any() else None)
        rows.append(r)
    return rows


DATA = {v: treat(v, t) for v, t in TAGS.items()}
PICK = {v: pick(D) for v, D in DATA.items()}

# ---------------------------------------------------------------- rate images with the chosen pixels
fig, ax = plt.subplots(2, 1, figsize=(10, 6.4))
for a, (v, D) in zip(ax, DATA.items()):
    rate = D['X'][0]/D['tk'][0]
    ext = (D['cols'][0] - .5, D['cols'][-1] + .5, D['rows'][0] - .5, D['rows'][-1] + .5)
    im = a.imshow(np.maximum(rate, 10)/1e3, origin='lower', extent=ext, aspect='auto', cmap='magma',
                  norm=matplotlib.colors.LogNorm(vmin=0.05, vmax=30))
    for k, (i, j, lab) in enumerate(PICK[v]):
        a.add_patch(plt.Rectangle((D['cols'][j] - .5, D['rows'][i] - .5), 1, 1, fill=False, ec='#00E5FF', lw=1.8))
        a.text(D['cols'][j] + 0.75, D['rows'][i], str(k + 1), color='#00E5FF',
               ha='left', va='center', fontsize=9, fontweight='bold')
    a.set_title(f'{NAME[v]}: counts in the first group (kDN per group); numbered boxes: pixels of the ramp figure',
                loc='left', fontsize=9.5)
    a.set_ylabel('row')
    fig.colorbar(im, ax=a, pad=0.01, label='kDN / group')
ax[-1].set_xlabel('column (dispersion; wavelength increases to the right)')
fig.tight_layout()
fig.savefig(FIG/'fig_rates.png', dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- observed against linear, six pixels
for v, D in DATA.items():
    fig = plt.figure(figsize=(11, 8.6))
    gs = fig.add_gridspec(4, 3, height_ratios=[2.3, 1, 2.3, 1], hspace=0.62, wspace=0.28)
    for k, (i, j, lab) in enumerate(PICK[v]):
        r0, c0 = 2*(k // 3), k % 3
        a = fig.add_subplot(gs[r0, c0])
        b = fig.add_subplot(gs[r0 + 1, c0], sharex=a)
        x, y = D['lin'][:, i, j]/1e3, D['X'][:, i, j]/1e3
        hi = max(x.max(), y.max())*1.06
        a.plot([0, hi], [0, hi], ':', color='0.55', lw=1, label='linear (no non-linearity)')
        b.axhline(0, color='0.6', lw=0.8)
        for t in TR:
            Mk, keep, Mx = D['out'][t]
            mk, mx = Mk[:, i, j], Mx[:, i, j]
            if t == 'physical':
                a.plot(np.r_[0, x], np.r_[0, mx/1e3], LS[t], color=COL[t], lw=2, label=LAB[t])
                b.plot(x, mx - D['X'][:, i, j], LS[t], marker='o', ms=4, color=COL[t], lw=1.6)
                continue
            if np.all(np.isnan(mx)):
                continue
            a.plot(x, mx/1e3, LS[t], color=COL[t], lw=1.2, alpha=0.55)
            a.plot(x, mk/1e3, LS[t], marker='s', ms=4, color=COL[t], lw=2, label=LAB[t])
            b.plot(x, mx - D['X'][:, i, j], LS[t], color=COL[t], lw=1.0, alpha=0.55)
            b.plot(x, mk - D['X'][:, i, j], LS[t], marker='s', ms=4, color=COL[t], lw=1.6)
        a.plot(x, y, 'o', color=INK, ms=6, zorder=5, label='observed')
        fl = ~D['keep'][:, i, j]
        if fl.any():
            x0 = x[np.argmax(fl)] - 0.5*(x[1] - x[0])
            for s_ in (a, b):
                s_.axvspan(x0, hi, color='0.85', alpha=0.5, lw=0, zorder=0)
        a.set_xlim(0, hi)
        a.set_ylim(0, hi)
        a.set_title(f'{k + 1}: row {D["rows"][i]}, column {D["cols"][j]}, {lab}', fontsize=9, loc='left')
        if c0 == 0:
            a.set_ylabel('observed counts (kDN)')
            b.set_ylabel('model − data (DN)')
        b.set_xlabel('linear counts: light × time (kDN)')
        plt.setp(a.get_xticklabels(), visible=False)
        lim = np.nanmax(np.abs([D['out'][t][2][:, i, j] - D['X'][:, i, j] for t in TR]))
        b.set_ylim(-min(lim*1.15, 6e3), min(lim*1.15, 6e3))
        if k == 0:
            hdl, lbl = a.get_legend_handles_labels()
    hdl.append(plt.Rectangle((0, 0), 1, 1, color='0.85', alpha=0.5))
    lbl.append('flagged saturated (pipeline drops these groups)')
    fig.legend(hdl, lbl, loc='upper center', ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f'{NAME[v]}: observed against linear counts for six pixels near saturation, {D["ng"]} groups. '
                 'Faint lines: the pipeline curve extrapolated past the flag', fontsize=10, y=1.03)
    fig.savefig(FIG/f'fig_linobs_{v}.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

# ---------------------------------------------------------------- mean residual images
def resid_map(name, signed):
    fig, ax = plt.subplots(len(DATA), 3, figsize=(13, 6.0), sharex='row', sharey='row')
    for q, (v, D) in enumerate(DATA.items()):
        ext = (D['cols'][0] - .5, D['cols'][-1] + .5, D['rows'][0] - .5, D['rows'][-1] + .5)
        for m, t in enumerate(TR):
            E = D['out'][t][0] - D['X']
            with np.errstate(all='ignore'):
                R = np.nanmean(E, 0) if signed else np.nanmean(np.abs(E), 0)
            a = ax[q, m]
            a.set_facecolor('0.6')
            if signed:
                im = a.imshow(R, origin='lower', extent=ext, aspect='auto', cmap='RdBu_r',
                              norm=SymLogNorm(linthresh=30, vmin=-3000, vmax=3000, base=10))
            else:
                im = a.imshow(np.maximum(R, 1), origin='lower', extent=ext, aspect='auto', cmap='viridis',
                              norm=matplotlib.colors.LogNorm(vmin=3, vmax=5000))
            for k, (i, j, _) in enumerate(PICK[v]):
                a.add_patch(plt.Rectangle((D['cols'][j] - .5, D['rows'][i] - .5), 1, 1, fill=False,
                                          ec='k' if signed else 'w', lw=0.9))
            a.set_title(f'{NAME[v].split(" (")[0]}: {LAB[t]}', fontsize=9, loc='left')
            if m == 0:
                a.set_ylabel('row')
            a.set_xlabel('column')
    fig.subplots_adjust(hspace=0.35)
    lab = ('mean of model − data over the groups kept (DN)' if signed
           else 'mean |model − data| over the groups kept (DN)') + '; grey: no group kept'
    fig.colorbar(im, ax=ax, pad=0.01, label=lab,
                 ticks=[-3000, -1000, -300, -100, -30, 0, 30, 100, 300, 1000, 3000] if signed
                 else [3, 10, 30, 100, 300, 1000, 3000])
    fig.savefig(FIG/name, dpi=150, bbox_inches='tight')
    plt.close(fig)


resid_map('fig_resid2d.png', False)
resid_map('fig_resid2d_signed.png', True)

# ---------------------------------------------------------------- statistics
lines = ['median |model - data| of the counts gained per group: DN / noise units (pixel-groups); '
         'classes of pixel-groups by the counts of the group']
for v, D in DATA.items():
    lines.append(f'\n{v} (phys_{TAGS[v]}); pixels picked: '
                 + '; '.join(f'{k + 1} r{D["rows"][i]} c{D["cols"][j]} {lab}' for k, (i, j, lab) in enumerate(PICK[v])))
    lines.append(f'  groups flagged saturated: {(~D["keep"]).sum()} of {D["keep"].size}')
    lines.append(f'  {"class":22s} ' + ' '.join(f'{t:>24s}' for t in TR + ('physical, CRDS groups',)))
    for r in stats(D):
        lines.append(f'  {r[0]:22s} ' + ' '.join(f'{"--":>24s}' if s is None else f'{s[0]:7.0f} {s[1]:6.1f} ({s[2]:5d})'.rjust(24)
                                                 for s in r[1:]))
txt = '\n'.join(lines)
print(txt)
(OUT/'model_doc_stats.txt').write_text(txt + '\n')
