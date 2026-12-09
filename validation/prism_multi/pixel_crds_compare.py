"""Held-out visit of a pixel_phys.py run against the CRDS pipeline treatment of the same ramps.

CRDS treatment (as calwebb_detector1 does it on the median ramps):
  saturation  a group is flagged when the raw counts (data + superbias) reach the CRDS threshold
              (saturation 0028), and so are all later groups; with grow1 also the 8 neighbours
              (n_pix_grow_sat = 1, the pipeline default), with grow0 only the pixel
  linearity   CRDS SUB512 polynomial (0024, full polynomial as the pipeline applies it)
  ramp fit    straight line (intercept and slope) through the linearised groups kept; a single
              kept group gives slope = counts/group. Predictions go back to recorded counts by
              inverting the polynomial, only for the kept groups (the pipeline discards the rest).
Lamp treatments, the same saturation flags and line fit with the linearity from the in-flight lamp
ramps instead of CRDS: 'lamp' the shared own curve (lamp_own_curve.npy, what pixel_phys.py starts
its response from), 'lamp/pix' that curve plus the per-pixel second and third powers of
lamp_pixel_curves.py (pixels without a lamp fit keep the shared curve).
All are scored as pixel_phys.py does: |model - data| of the counts gained per group, in DN
and in noise units, per class of pixel; once on the groups CRDS keeps, once on all groups (physical
model only). Plot: ramps of the core rows, data, physical model and CRDS (kept groups).
  python prism_multi/pixel_crds_compare.py <phys tag> [column ...]   (from validation/)
Output: prism_multi/doc/pixel/crds_vs_<tag>.png and runs/prism_multi/pixel/crds_vs_<tag>.txt
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
from astropy.io import fits

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, 'prism_multi')
import prism_colsum_lc as C  # noqa: E402

TAG = sys.argv[1]
COLS = [int(a) for a in sys.argv[2:]] or [96, 104, 112, 120]
OUT = Path('runs/prism_multi/pixel')
REFS = Path.home()/'crds_cache/references/jwst/nirspec'
SUPERBIAS = 'jwst_nirspec_superbias_0546.fits'     # NRS1 SUB512, use after 2025-11-22
SATURATION = 'jwst_nirspec_saturation_0028.fits'   # NRS1, rows 895-1154 (1-based), all columns
LINEARITY = 'jwst_nirspec_linearity_0024.fits'     # SUB512 strip: subarray row + 64, column + 1024
SIG, NINT = 3., 200                                 # as pixel_phys.py
ROWS = (13, 14, 15, 16, 17)
INK, PHYS, CRDS_C, LAMP_C = '#222222', '#0072B2', '#D55E00', '#009E73'
LAMPDIR = Path('runs/prism_multi/brainstorm')

z = np.load(OUT/f'phys_{TAG}.npz')
X, S = z['test_recorded'].astype(float), z['test_model'].astype(float)
rows, cols = z['rows'], z['cols']
VISIT = str(z['test']) if 'test' in z.files else 'wasp39'
ng = X.shape[0]
ri, ci = np.asarray(rows), np.asarray(cols)

bias = fits.getdata(REFS/SUPERBIAS, 'SCI').astype(float)[np.ix_(ri, ci)]
sat = fits.getdata(REFS/SATURATION, 'SCI').astype(float)[np.ix_(64 + ri, 1024 + ci)]
lin = fits.getdata(REFS/LINEARITY, 'COEFFS').astype(float)[:, 64 + ri][:, :, 1024 + ci]
E_LAMP = np.load(LAMPDIR/'lamp_own_curve.npy')
_lp = np.load(LAMPDIR/'lamp_pixel_curves.npz')
PA, PB = (np.nan_to_num(_lp[k][np.ix_(ri, ci)]) for k in ('a', 'b'))
REACH = _lp['reach'][np.ix_(ri, ci)]
SC_L = 6e4


def curve(kind):
    """Linearising function and its derivative for one treatment."""
    if kind == 'crds':
        dl = [k*c for k, c in enumerate(lin)][1:]
        return (lambda x: sum(c*x**k for k, c in enumerate(lin)),
                lambda x: sum(c*x**k for k, c in enumerate(dl)))
    a, b = (PA, PB) if kind == 'lamp/pix' else (0., 0.)

    def f(x):
        u = x/SC_L
        return (u + sum(c*u**(n + 2) for n, c in enumerate(E_LAMP)) + a*u**2 + b*u**3)*SC_L

    def d(x):
        u = x/SC_L
        return 1 + sum(c*(n + 2)*u**(n + 1) for n, c in enumerate(E_LAMP)) + 2*a*u + 3*b*u**2
    return f, d


def unlinearise(y, f, d):
    """Recorded counts whose linearised value is y (Newton, per pixel)."""
    x = np.array(y, float)
    for _ in range(30):
        x = x - (f(x) - y)/d(x)
    return x


def flags(grow):
    hit = X + bias[None] >= sat[None]
    if grow:
        P = np.pad(hit, ((0, 0), (1, 1), (1, 1)))
        hit = np.zeros_like(hit)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                hit |= P[:, 1 + dy:1 + dy + hit.shape[1], 1 + dx:1 + dx + hit.shape[2]]
    return np.maximum.accumulate(hit, axis=0)       # once flagged, later groups too


def crds_model(grow, kind='crds'):
    f, d = curve(kind)
    bad = flags(grow)
    keep = ~bad
    Y = f(X)
    g = np.arange(1, ng + 1, dtype=float)[:, None, None]
    n = keep.sum(0)
    w = keep.astype(float)
    gm = (w*g).sum(0)/np.maximum(n, 1)
    ym = (w*Y).sum(0)/np.maximum(n, 1)
    slope = (w*(g - gm)*(Y - ym)).sum(0)/np.maximum((w*(g - gm)**2).sum(0), 1e-9)
    icpt = ym - slope*gm
    one = n == 1
    slope = np.where(one, (w*Y).sum(0), slope)     # one group: counts/group, no intercept
    icpt = np.where(one, 0., icpt)
    M = unlinearise(icpt[None] + slope[None]*g, f, d)
    return np.where(keep, M, np.nan), keep, n


def gains(A):
    return np.diff(np.concatenate([np.zeros_like(A[:1]), A]), axis=0)


g_ = np.maximum(gains(X), 0.)
SGM = np.sqrt(SIG**2 + 0.5*np.pi/NINT*(g_/C.GAIN + 2*C.READ_NOISE**2))


def class_masks(R):
    pk = np.maximum.reduce([np.roll(R, s_, axis=a) for s_, a in ((1, 1), (-1, 1), (1, 2), (-1, 2))])
    full = pk > 53e3
    return (('quiet, 1-5 kDN', (R > 1e3) & (R < 5e3) & ~full),
            ('own 5-20 kDN', (R >= 5e3) & (R < 2e4) & ~full),
            ('own 20-40 kDN', (R >= 2e4) & (R < 4e4) & ~full),
            ('own 40-53 kDN', (R >= 4e4) & (R < 5.3e4) & ~full),
            ('own < 40 kDN, next to > 53', (R < 4e4) & full),
            ('own > 53 kDN', R >= 5.3e4))


def stat(M, sel):
    e = np.abs(gains(M) - gains(X))
    ok = sel & np.isfinite(e)
    if not ok.any():
        return '        --          '
    return f'{np.median(e[ok]):6.0f} DN {np.median((e/SGM)[ok]):5.1f} sig ({ok.sum():4d})'


lines = [f'{VISIT}: physical model phys_{TAG} against the CRDS pipeline treatment '
         f'({SUPERBIAS}, {SATURATION}, {LINEARITY})',
         'median |model - data| of the counts gained per group, DN and noise units (number of '
         'pixel-groups); classes by the recorded counts of the group, as in pixel_phys.py']
res = {}
for grow in (1, 0):
    M, keep, n = crds_model(grow)
    res[grow] = (M, keep)
    lines.append(f'\nCRDS saturation {"grown to the 8 neighbours (pipeline default)" if grow else "pixel only"}: '
                 f'groups kept per pixel, core rows 13-17: ' + ' '.join(f'{k} groups {np.sum(n[[list(rows).index(r) for r in ROWS]] == k)}'
                          for k in range(ng + 1)))
    lines.append(f'  {"class":28s} {"CRDS, kept groups":>26s} {"physical, same groups":>26s} '
                 f'{"physical, all groups":>26s}')
    for lab, sel2 in class_masks(X):
        lines.append(f'  {lab:28s} {stat(M, sel2 & keep):>26s} {stat(np.where(keep, S, np.nan), sel2 & keep):>26s} '
                     f'{stat(S, sel2):>26s}')
    if grow:
        lines.append(f'  same flags and line fit, other linearity:  {"lamp, shared curve":>26s} {"lamp, per pixel":>26s}')
        res['lamp'] = crds_model(1, 'lamp')[0]
        res['lamp/pix'] = crds_model(1, 'lamp/pix')[0]
        for lab, sel2 in class_masks(X):
            lines.append(f'  {lab:28s} {"":14s} {stat(res["lamp"], sel2 & keep):>26s} {stat(res["lamp/pix"], sel2 & keep):>26s}')
        lines.append(f'  lamp reach (DN above reset) in the core rows 13-17: median {np.nanmedian(REACH[[list(rows).index(r) for r in ROWS]]):.0f}; '
                     f'pixels with a per-pixel lamp fit {np.isfinite(_lp["a"][np.ix_(ri, ci)]).mean():.2f}')
    lines.append(f'  groups discarded by CRDS (all pixels of the patch): {(~keep).sum()} of {keep.size} '
                 f'({100*(~keep).mean():.1f}%); pixels that keep < 2 groups: {(n < 2).sum()}')
txt = '\n'.join(lines)
print(txt)
(OUT/f'crds_vs_{TAG}.txt').write_text(txt + '\n')

# ---------------------------------------------------------------- plot
M, keep = res[1]
g = np.arange(1, ng + 1)
fig, ax = plt.subplots(2*len(ROWS), len(COLS), figsize=(3.2*len(COLS), 3.3*len(ROWS)), sharex=True,
                       gridspec_kw=dict(height_ratios=[2.2, 1]*len(ROWS), hspace=0.35, wspace=0.42))
WL = C.wavelengths(np.array(COLS))
for q, r in enumerate(ROWS):                      # detector rows down the page, columns across
    i = list(rows).index(r)
    for m, col in enumerate(COLS):
        j = list(cols).index(col)
        a, b = ax[2*q, m], ax[2*q + 1, m]
        a.plot(g, X[:, i, j]/1e3, 'o', color=INK, ms=7, label='data (recorded)', zorder=3)
        a.plot(g, S[:, i, j]/1e3, '-', color=PHYS, lw=2, label=f'physical (phys_{TAG})')
        a.plot(g, M[:, i, j]/1e3, '--', color=CRDS_C, lw=2, label='CRDS (kept groups)')
        a.plot(g, res['lamp/pix'][:, i, j]/1e3, ':', color=LAMP_C, lw=2, label='lamp per pixel, same line fit')
        dg = g[~keep[:, i, j]]
        if len(dg):
            a.axvspan(dg[0] - 0.5, g[-1] + 0.5, color=CRDS_C, alpha=0.08, lw=0,
                      label='discarded by CRDS (saturation, grown)')
        b.axhline(0, color='0.6', lw=0.8)
        b.plot(g, S[:, i, j] - X[:, i, j], '-o', color=PHYS, lw=2, ms=5)
        b.plot(g, M[:, i, j] - X[:, i, j], '--o', color=CRDS_C, lw=2, ms=5)
        b.plot(g, res['lamp/pix'][:, i, j] - X[:, i, j], ':o', color=LAMP_C, lw=2, ms=5)
        a.set_title(f'row {r}, column {col} ({WL[m]:.2f} µm)', fontsize=10)
        if m == 0:
            a.set_ylabel('counts (kDN)')
            b.set_ylabel('model - data (DN)')
        if q == len(ROWS) - 1:
            b.set_xlabel('group')
        b.set_xticks(g)
        for s_ in (a, b):
            s_.spines[['top', 'right']].set_visible(False)
h_, l_ = [], []
for a in ax[::2].ravel():
    for hh, ll in zip(*a.get_legend_handles_labels()):
        if ll not in l_:
            h_.append(hh)
            l_.append(ll)
fig.subplots_adjust(top=0.955)
fig.legend(h_, l_, loc='upper center', ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.985))
NAME = {'wasp39': 'WASP-39 out of transit', 'trappist1new': 'TRAPPIST-1, jw09256 o013 (not trained)'}.get(VISIT, VISIT)
fig.suptitle(f'{NAME}: recorded counts up the ramp, physical model and CRDS pipeline; below, model minus data',
             fontsize=12, y=1.0)
out = Path('prism_multi/doc/pixel')/f'crds_vs_{TAG}.png'
fig.savefig(out, dpi=110, bbox_inches='tight')
print('saved', out)
