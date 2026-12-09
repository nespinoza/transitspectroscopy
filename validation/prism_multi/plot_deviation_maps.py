"""Pictures for the per-pixel argument: where linearised group differences deviate from a constant rate.

For an exposure's median ramp (rows 4-27, the joint_migration_explore.py loader), each pixel's group differences
d_k are corrected by a model and should then be the same in every group difference (constant light):
  raw      d_k                                       (no correction)
  box G    d_k + sum c_n dT_n,k                      (the curve from 3-column full-height boxes; no migration)
  M1       d_k + sum c_n dT_n,k - Z_k . a            (curve and eta = 1 migration fitted on all pixels)
Deviation image: fitted linear trend of the corrected differences over the pixel's valid group differences (same validity as
the fit: +-2 row, +-1 column neighbourhood below LFILL), expressed as the fractional change from the first to the
last valid group difference (%). A perfect model gives 0 everywhere.
Figures:
  dev_maps_<exp>.png       level map + the three deviation images (whole subarray, and a zoom with square pixels)
  gdiff_models_<exp>.png   group differences vs group for the column-peak pixel and its +-1, +-2 row neighbours,
                           data with the box-G and M1 models (each with its own profiled rate); residual = model - data
  curve_by_column.png      box curve at 10 and 20 kDN in 20-column bands, two independent halves of the exposures
  python prism_multi/plot_deviation_maps.py [exp ...]   (from validation/)
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                       # noqa: E402
import numpy as np                                                    # noqa: E402

sys.argv += [] if len(sys.argv) > 1 else ['wasp39', 'trappist1_1331o001', 'kepler51']
import glob                                                           # noqa: E402

OUT = Path('runs/prism_multi/diff')
DOC = Path('prism_multi/doc/box_conservation')
SC, NC, LFILL, SKIP_S, RN = 6e4, 3, 38e3, 80.0, 7.0
RW = np.arange(4, 28)
HOT = np.array([124, 125, 126, 129, 130, 131, 256, 257, 258])
OFFS = {'1 row': [(1, 0), (-1, 0)], '2 rows': [(2, 0), (-2, 0)], '1 col': [(0, 1), (0, -1)],
        'diag': [(1, 1), (1, -1), (-1, 1), (-1, -1)]}
M = 2
C_BOX = np.array([0.15621, 0.00915, 0.04069])
import os                                                              # noqa: E402
REACH = int(os.environ.get('JM_REACH', '2'))                           # rows checked for a fill, as the fit
SUF = f'_R{REACH}' if REACH != 2 else ''
P_M1 = np.load(OUT/f'joint_migration_explore{SUF}.npz')['p_M1']
# CRDS NRS1 linearity, per pixel: subarray (r, c) is full-frame (958 + r, 1024 + c), 0-based (SUBSTRT 959, 1025).
# 0024 = the SUB512 strip (rows 895-1154), what the pipeline uses for these data; 0022 = full frame.
from astropy.io import fits                                           # noqa: E402
_REFS = Path.home()/'crds_cache/references/jwst/nirspec'
LIN = {'crds24': fits.getdata(_REFS/'jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)[:, 64 + RW, 1024:1536],
       'crds22': fits.getdata(_REFS/'jwst_nirspec_linearity_0022.fits', 'COEFFS').astype(float)[:, 958 + RW, 1024:1536]}
# optional richer flow law from joint_flow_law.py (env PDM_LAW = law name, PDM_LAWFILE = npz tag)
import flow_law as FL                                                  # noqa: E402
LAW = os.environ.get('PDM_LAW')
if LAW:
    _z = np.load(OUT/f'joint_flow_law_{os.environ.get("PDM_LAWFILE", "round2")}.npz')
    _i = list(_z['laws']).index(LAW)
    _terms = [tuple(t.split(' | ')) for t in _z['terms']]
    LAW_TERMS = [_terms[j - NC] for j in _z[f'idx_{_i}'][NC:]]
    LAW_P = _z[f'p_{_i}']
LABEL = {'law': f'new flow law: {LAW}', 'raw': 'no correction', 'box': 'box curve G only (no migration)',
         'crds24': 'CRDS linearity 0024 (SUB512 strip, pipeline default)', 'crds22': 'CRDS linearity 0022 (full frame)',
         'm1': 'curve + charge migration fitted on all pixels (M1, eta = 1)'}


def visit_files():
    vs = {}
    for f in sorted(glob.glob('runs/prism_multi/full/full_*-seg*.npz')
                    + glob.glob('runs/prism_multi/frame/frame_*-seg*.npz')):
        if f.endswith('.part.npz'):
            continue
        name = re.sub(r'-seg\d+\.npz$', '', Path(f).name)
        v = re.sub(r'_\d{5}_\d{5}$', '', name.split('_', 1)[1])
        if Path(f).name.startswith('frame_') and v == 'ph2':
            v = v + '_' + name.split('_')[-2]
        vs.setdefault(v, []).append(f)
    return vs


def median_ramp(files):
    meds, nbs = [], []
    for i, f in enumerate(files):
        z = np.load(f)
        h = json.loads(str(z['header']))
        R = (z['blk'] - z['bgblk'][:, :, None])[:, :, RW]
        if i == 0:
            tint = float(h['TGROUP'])*(int(h['NGROUPS']) + 1)
            R = R[int(np.ceil(SKIP_S/(tint*int(z['block'])))):]
        meds.append(np.median(R, axis=0))
        nbs.append(len(R))
    return np.average(meds, axis=0, weights=nbs), sum(nbs)*int(z['block'])


def bad_fix(X):
    g = X[1] - X[0]
    nb = np.stack([np.roll(g, s, axis=1) for s in (-2, -1, 1, 2)])
    m = np.median(nb, axis=0)
    s = 1.4826*np.median(np.abs(nb - m), axis=0)
    bad = np.abs(g - m) > 8*np.maximum(s, 0.15*np.abs(m)) + 30
    bad[:, HOT] = False
    Xn = np.median(np.stack([np.roll(X, s_, axis=-1) for s_ in (-2, -1, 1, 2)]), axis=0)
    return np.where(bad[None], Xn, X)


def shift(a, dr, dc):
    return np.roll(np.roll(a, -dr, -2), -dc, -1)


def corrected(X):
    """Group differences under the three models, validity mask, mid-group levels."""
    dX = np.diff(X, axis=0)
    dT = np.diff(np.stack([X*(X/SC)**(n + 1) for n in range(NC)]), axis=1)
    Xm = 0.5*(X[1:] + X[:-1])
    nbmax = X.copy()
    for dr in range(-REACH, REACH + 1):
        for dc in (-1, 0, 1):
            nbmax = np.maximum(nbmax, shift(X, dr, dc))
    ok = np.cumprod(nbmax[1:] < LFILL, axis=0).astype(bool)
    Fobs = (dX*ok).sum(0)/np.maximum(ok.sum(0), 1)
    Z = []
    for offs in OFFS.values():
        for m in range(1, M + 1):
            gm = (Xm/SC)**m
            za = np.zeros_like(Xm)
            zb = np.zeros_like(Xm)
            for dr, dc in offs:
                f = (gm - shift(gm, dr, dc))*0.5*(Fobs + shift(Fobs, dr, dc))[None]
                za -= np.maximum(f, 0)
                zb -= np.minimum(f, 0)
            Z += [za, zb]
    Z = np.stack(Z)
    box = dX + np.tensordot(C_BOX, dT, 1)
    m1 = dX + np.tensordot(P_M1[:NC], dT, 1) - np.tensordot(P_M1[NC:], Z, 1)
    out = {}
    for key, c in LIN.items():
        c = np.nan_to_num(c)
        c1 = np.where(c[1] > 0.5, c[1], 1.0)
        dQ = sum(c[n][None]*np.diff(X**n, axis=0) for n in range(1, len(c)))/c1[None]
        out[key] = dQ
        out['dT' + key] = dQ - dX
    if LAW:
        Fv = (dX*ok).sum(0)/np.maximum(ok.sum(0), 1)
        Zl = FL.flow_terms(X, Fv, set(LAW_TERMS))
        dTl = np.tensordot(LAW_P[:NC], dT, 1) - sum(a*Zl[t] for a, t in zip(LAW_P[NC:], LAW_TERMS))
        out['law'] = dX + dTl
        out['dTlaw'] = dTl
    return dict(raw=dX, box=box, m1=m1, ok=ok, Xm=Xm, X=X, **out,
                Zm=np.tensordot(P_M1[NC:], Z, 1), dTbox=np.tensordot(C_BOX, dT, 1),
                dTm1=np.tensordot(P_M1[:NC], dT, 1))


def trend(d, ok):
    """Fractional change first -> last valid group difference from a straight-line fit over the valid group differences."""
    k = np.arange(d.shape[0])[:, None, None]*np.ones_like(d)
    n = ok.sum(0)
    nn = np.maximum(n, 1)
    km = (k*ok).sum(0)/nn
    F = (d*ok).sum(0)/nn
    b = ((k - km)*(d - F)*ok).sum(0)/np.maximum(((k - km)**2*ok).sum(0), 1e-9)
    span = (np.where(ok, k, -1).max(0) - np.where(ok, k, 1e9).min(0))
    return b*span/np.where(F > 0, F, np.nan), F, n


def dev_maps(v, C, nint):
    ok = C['ok']
    good = None
    maps = {}
    for key in KEYS:
        t, F, n = trend(C[key], ok)
        if good is None:
            good = (F > 150) & (n >= 3)
            good[:, np.clip(np.r_[HOT - 1, HOT, HOT + 1], 0, 511)] = False
            good[[0, 1, -2, -1]] = False
        maps[key] = np.where(good, t*100, np.nan)
    lastlev = np.where(ok.any(0), np.take_along_axis(C['X'][1:], (ok.sum(0, keepdims=True)).clip(1) - 1, 0)[0],
                       np.nan)
    lit = np.where(np.isfinite(maps['raw']).any(0))[0]
    c0, c1 = lit.min(), lit.max()
    zc = int(np.nanargmax(np.where(good, C['X'][-1], np.nan)) % 512)
    zc = min(max(zc, c0 + 30), c1 - 30)
    zoom = slice(zc - 30, zc + 31)
    rows = RW
    titles = LABEL
    lim = max(np.nanpercentile(np.abs(maps['raw']), 98), 1.0)
    lim = float(np.ceil(lim))
    seq = KEYS + (KEYS[-1],)
    fig = plt.figure(figsize=(15, 2.75*(len(seq) + 1)))
    gs = fig.add_gridspec(len(seq) + 1, 2, width_ratios=[3.2, 1], hspace=0.45, wspace=0.08)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('0.85')
    ext = (-0.5, 511.5, rows[-1] + 0.5, rows[0] - 0.5)
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(lastlev/1e3, aspect='auto', extent=ext, cmap='viridis', vmin=0, vmax=LFILL/1e3)
    ax.set_xlim(c0 - 3, c1 + 3)
    ax.axvspan(zoom.start, zoom.stop, fill=False, ec='w', lw=1)
    ax.set_title(f'{v}: level at the end of the last valid group difference (kDN); white box = zoom')
    ax.set_ylabel('row')
    fig.colorbar(im, ax=ax, pad=0.01)
    axz = fig.add_subplot(gs[0, 1])
    axz.imshow(lastlev[:, zoom]/1e3, extent=(zoom.start - 0.5, zoom.stop - 0.5, rows[-1] + 0.5, rows[0] - 0.5),
               cmap='viridis', vmin=0, vmax=LFILL/1e3)
    for i, key in enumerate(seq):
        if i == len(seq) - 1:
            lim = 2.0
        ax = fig.add_subplot(gs[i + 1, 0])
        im = ax.imshow(maps[key], aspect='auto', extent=ext, cmap=cmap, vmin=-lim, vmax=lim, interpolation='nearest')
        ax.set_xlim(c0 - 3, c1 + 3)
        med = np.nanmedian(np.abs(maps[key]))
        ax.set_title(('[same, colour scale +-2%] ' if i == len(seq) - 1 else '') + f'{titles[key]}: change of the corrected group difference, first to last valid group difference (%); '
                     f'median |.| {med:.2f}%')
        ax.set_ylabel('row')
        fig.colorbar(im, ax=ax, pad=0.01)
        axz = fig.add_subplot(gs[i + 1, 1])
        axz.imshow(maps[key][:, zoom], extent=(zoom.start - 0.5, zoom.stop - 0.5, rows[-1] + 0.5, rows[0] - 0.5),
                   cmap=cmap, vmin=-lim, vmax=lim, interpolation='nearest')
    ax.set_xlabel('column')
    axz.set_xlabel('column')
    fig.text(0.5, 0.005, f'{nint} integrations in the median ramp; grey: rate < 150 DN/group, < 3 valid group differences, '
             'hot columns, or edge rows. Red = the group difference grows over the ramp, blue = it shrinks.',
             ha='center', fontsize=9)
    fig.savefig(DOC/f'dev_maps_{v}{SUF}.png', dpi=110, bbox_inches='tight')
    plt.close(fig)
    return maps, good


def gdiff_plot(v, C, nint, cols):
    ok = C['ok']
    fig, axs = plt.subplots(3*len(cols), 5, figsize=(17, 5.6*len(cols)), sharex=True,
                            gridspec_kw=dict(height_ratios=[2.2, 1, 0.55]*len(cols), hspace=0.12, wspace=0.28))
    for a in axs[2::3].ravel():
        a.set_visible(False)
    axs = np.delete(axs, np.s_[2::3], axis=0)
    ng = ok.shape[0]
    k = np.arange(1, ng + 1)
    for ci, col in enumerate(cols):
        pk = int(np.argmax(C['raw'][0, :, col]))
        for j, dr in enumerate((-2, -1, 0, 1, 2)):
            r = pk + dr
            ax, axr = axs[2*ci, j], axs[2*ci + 1, j]
            o = ok[:, r, col]
            d = C['raw'][:, r, col]
            if o.sum() < 2:
                ax.text(0.5, 0.5, 'fewer than 2 valid group differences', transform=ax.transAxes, ha='center')
                continue
            F = (d*o).sum()/o.sum()
            sig = np.sqrt((max(F, 0) + 2*RN**2)/nint)*1.2533
            ax.errorbar(k[o], d[o], sig, fmt='o', color='k', ms=4, label='data (valid group differences)', zorder=3)
            ax.plot(k[~o], d[~o], 'o', mfc='none', mec='0.6', ms=4, label='data (neighbourhood above 38 kDN)')
            for key, corr, colr, lab in (('box', C['dTbox'], 'tab:orange', 'box curve G only'),
                                         ('crds24', C['dTcrds24'], 'tab:red', 'CRDS 0024 (pipeline)'),
                                         ('crds22', C['dTcrds22'], 'tab:purple', 'CRDS 0022 (full frame)'),
                                         ('m1', C['dTm1'] - C['Zm'], 'tab:blue', 'M1: curve + migration'),
                                         ('law', C.get('dTlaw'), 'tab:green', 'new flow law')):
                if corr is None or key not in GD_KEYS:
                    continue
                cc = corr[:, r, col]
                Fm = ((d + cc)*o).sum()/o.sum()
                mod = Fm - cc
                ax.plot(k[o], mod[o], color=colr, lw=2 if key in ('box', 'm1') else 1.4,
                        ls='-' if key in ('box', 'm1', 'law') else '--', label=lab)
                axr.plot(k[o], mod[o] - d[o], 'o-', color=colr, ms=3)
            axr.axhline(0, color='k', lw=0.6)
            axr.fill_between(k[o], -sig, sig, color='0.85', zorder=0)
            lev = C['X'][1:, r, col][o][-1]
            ax.set_title(f'col {col}, row {RW[r]} ({dr:+d} from peak)\nlevel at last valid group difference {lev/1e3:.1f} kDN',
                         fontsize=9)
            if j == 0:
                ax.set_ylabel('group difference (DN/group)')
                axr.set_ylabel('model - data (DN)')
            if True:
                axr.set_xlabel('group difference k (CDS: X_k+1 - X_k)')
                axr.xaxis.set_tick_params(labelbottom=True)
            ylo, yhi = d[o].min(), d[o].max()
            pad = 0.15*(yhi - ylo) + 1
            ax.set_ylim(ylo - pad, yhi + pad)
    axs[0, 0].legend(fontsize=7, loc='lower left')
    fig.suptitle(f'{v}: observed group differences and models (each model with its own profiled rate; grey band '
                 f'= 1 sigma noise of the median ramp, {nint} integrations)', y=0.995)
    fig.savefig(DOC/f'gdiff_models_{v}{SUF}.png', dpi=100, bbox_inches='tight')
    plt.close(fig)


def curve_by_column():
    rows = []
    for ln in (OUT/'box_curve_by_column.txt').read_text().splitlines():
        m = re.match(r'\s+cols (\d+)-(\d+) (all|half A|half B)\s+(\d+) boxes, 90% peak below\s+([\d.]+)k:(.*)', ln)
        if m:
            vals = [tuple(map(float, x.split('+-'))) for x in m.group(6).split()]
            rows.append((int(m.group(1)), int(m.group(2)), m.group(3), float(m.group(5)), vals))
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.6), sharex=True)
    for ax, (iv, lev) in zip(axs, ((2, 10), (3, 20))):
        for kind, off, mk, colr in (('all', 0, 'o', 'k'), ('half A', -2, 's', 'tab:blue'),
                                    ('half B', 2, '^', 'tab:orange')):
            for reach_ok in (True, False):
                sel = [r for r in rows if r[2] == kind and (r[3] >= lev) == reach_ok]
                if not sel:
                    continue
                x = np.array([(r[0] + r[1])/2 + off for r in sel])
                y = np.array([r[4][iv][0] for r in sel])
                e = np.array([r[4][iv][1] for r in sel])
                ax.errorbar(x, y, e, fmt=mk, color=colr, mfc=colr if reach_ok else 'none', ms=6, capsize=2,
                            label=f'{kind}' + ('' if reach_ok else ' (90% of boxes below this level: extrapolated)'))
        ylims = []
        for key, colr in (('crds24', 'tab:red'), ('crds22', 'tab:purple')):
            c = np.nan_to_num(LIN[key][:, 9:14])                      # subarray rows 13-17 (the trace)
            x = lev*1e3
            q = (sum(c[n]*x**n for n in range(1, len(c)))/np.where(c[1] > 0.5, c[1]*x, np.nan) - 1)*100
            q = np.nanmedian(q, axis=0)                               # per column
            cc = np.arange(512)
            bands = np.arange(16, 320, 20)
            yb = [np.nanmedian(q[(cc >= b) & (cc < b + 20)]) for b in bands]
            ylims.extend(yb)
            ax.plot(bands + 10, yb, '-', color=colr, lw=1.5, label=f'{LABEL[key]}, band median of rows 13-17')
        joint = sum(c*(lev*1e3/SC)**(n + 1) for n, c in enumerate(C_BOX))*100
        ax.axhline(joint, color='0.4', ls='--', label=f'joint curve {joint:.2f}%')
        ax.set_title(f'3-column box curve Q/X - 1 at {lev} kDN, 20-column bands')
        ax.set_xlabel('column (band centre)')
        ax.set_ylabel('Q/X - 1 (%)')
        ax.set_ylim(min(joint - 1.6, min(ylims) - 0.4), max(joint + 1.6, max(ylims) + 0.4))
        ax.set_xlim(10, 320)
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=3)
    fig.savefig(DOC/'curve_by_column.png', dpi=110, bbox_inches='tight')
    plt.close(fig)


KEYS = ('raw', 'box', 'crds24', 'crds22', 'm1') if not LAW else ('raw', 'box', 'crds24', 'm1', 'law')
GD_KEYS = ('box', 'crds24', 'crds22', 'm1') if not LAW else ('box', 'crds24', 'm1', 'law')
if LAW:
    SUF += '_law'
DOC.mkdir(parents=True, exist_ok=True)
curve_by_column()
vf = visit_files()
for v in sys.argv[1:]:
    R, nint = median_ramp(vf[v])
    X = bad_fix(R - R[:1] + (R[1] - R[0]))
    C = corrected(X)
    maps, good = dev_maps(v, C, nint)
    rate = np.where(good, C['raw'][0], 0)
    colpk = rate.max(0)
    # one column with the brightest valid pixel, one about 100 columns redder where still bright
    c1 = int(np.argmax(np.where(C['ok'].sum((0, 1)) > 0, colpk, 0)))
    cand = np.where((np.arange(512) > c1 + 80) & (colpk > 0.3*colpk[c1]))[0]
    cols = [c1] + ([int(cand[0])] if len(cand) else [])
    gdiff_plot(v, C, nint, cols)
    for key in KEYS:
        print(v, key, 'median |dev| %.3f%%' % np.nanmedian(np.abs(maps[key])), flush=True)
    print(v, 'columns', cols, flush=True)
