"""The reset level of group 1 in the science's own unlit pixels: does it move with the transit?

Intuition. The reset level (bias) is set once per integration and is the same in every read of the ramp, so it
is in group 1 only. Group 1's transit depth differs from group 2's on the TRAPPIST-1 visits as if group 1 carried
an offset that is a few DN per column (trace rows 11-19 summed) higher or lower during the transit than outside
it (1331 o001: -2.8, o002: +2.3, o003: -0.3, o104: -1.2 DN per column; from group1_offset.py). Light cannot tell
us the reset level in the lit columns, but the columns without light have the same rows, the same reset and the
same reduction: if the offset is the reset level of the rows, they show it.

From the full-frame products of prism_fetch_full.py, in bands of 16 columns:
- unlit bands (light gained after group 1 below LIGHT_MAX in every column) and faint ones (below FAINT_MAX);
- per integration and row, the group-1 level the pipeline uses (X1 - SB minus the background-row median of the
  column). In faint bands the light is taken out with the light gained after group 1:
  L1 - (Xlast - X1)/(ngroups - 1); its in-transit change is then the reset level's alone (the light term
  changes by (1 - a) F D, a ~ 0.995 the group-1/group-2 ratio: < 0.01 DN). The trace column sum S(t) is the sum
  of rows 11-19, averaged over the bands;
- whole-row events (a row jumping by more than 6 sigma in all unlit columns at once, e.g. the row-pair sweep of
  the 2022 dark) and the first integration are left out;
- in blocks of 20 integrations, S = quadratic in time + A p(t), p the transit shape (1 at the deepest) from the
  lit columns' group-2 gains; A is the change of the reset level in transit (DN per column), against the change
  group 1's depth needs. Errors: white (residual scatter) and red (the same fit with the transit shape moved to
  other times of the visit, the real one fitted too);
- the same per row, for the left and right bands apart and for two interleaved halves of the bands; controls:
  group 2's gain (no reset level in it), raw and light-subtracted the same way.
  python prism_multi/sci_reset_level.py <label>          (from validation/; e.g. trappist1_1331o001)
Output: runs/prism_multi/full/sci_reset_level_<label>.txt, prism_multi/doc/pixel/sci_reset_level_<label>.png
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

LAB = sys.argv[1]
D = Path('runs/prism_multi/full')
# change of group 1's offset in transit that its depth needs (D b of dd = c - D b/G1 on the lit columns of the same
# products, sci_reset_correct.py); before that has run, the values from the old block-median products
NEED = {'trappist1_1331o001': -2.8, 'trappist1_1331o002': +2.3, 'trappist1_1331o003': -0.3,
        'trappist1_1331o104': -1.2, 'trappist1_9256o013': -2.0, 'wasp39': -0.2}
if (D/'needed.json').exists():
    NEED.update({k: v[0] for k, v in json.loads((D/'needed.json').read_text()).items()})
DOC = Path('prism_multi/doc/pixel')
TR, BG = np.r_[11:20], np.r_[0:5, 27:32]
LIGHT_MAX, FAINT_MAX = 3.0, 600.0     # DN gained after group 1 (85th percentile of rows 8-23, every column of a band)
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def rstd(a, axis=None):
    return 1.4826*np.nanmedian(np.abs(a - np.nanmedian(a, axis=axis, keepdims=True)), axis=axis)


def shape(T, GA, cols_all):
    """Transit shape p(t), 1 at the deepest (pixel_transit_cut.py, running-median baseline)."""
    far = ((cols_all < 80) | (cols_all > 140)) & (np.median(GA, 0) > 2e3)
    w = GA[:, far].sum(1)
    w = w/np.median(w)
    sm = np.array([np.median(w[max(i - 4, 0):i + 5]) for i in range(len(w))])
    ok = np.ones(len(w), bool)
    for it in range(8):
        if it >= 4:
            th = (T - T.min())*24
            base = np.array([np.median(sm[ok & (np.abs(th - ti) < 0.75)]) if (ok & (np.abs(th - ti) < 0.75)).sum() > 20
                             else np.nan for ti in th])
            good = np.isfinite(base) & ok
            base = np.interp(th, th[good], base[good])
        else:
            base = np.polyval(np.polyfit(T[ok] - T.mean(), sm[ok], 2), T - T.mean())
        dip = 1 - sm/base
        ok = dip < 0.1*np.percentile(dip, 99)
    p = np.clip(1 - w/base, 0, None)
    p = np.array([np.median(p[max(i - 2, 0):i + 3]) for i in range(len(p))])
    p[ok] = 0.
    return p/np.percentile(p, 99)


def design(T, p):
    t = (T - T.mean())/np.ptp(T)
    return np.stack([np.ones_like(t), t, t**2, p], 1)


def fitA(y, T, p):
    """y = quadratic + A p; A, its white error, residuals. y (n,) or (n, m)."""
    M = design(T, p)
    c, *_ = np.linalg.lstsq(M, y, rcond=None)
    r = y - M @ c
    return c[3], rstd(r, 0)*np.sqrt(np.linalg.inv(M.T @ M)[3, 3]), r


def red_error(y, T, p, step=3, margin=5):
    """Scatter of A for the transit shape moved to other times of the visit (the real one also fitted, no overlap,
    no wrap-around): the error with the red noise of the reset level in it."""
    n = len(p)
    idx = np.flatnonzero(p > 0.05)
    out = []
    for k in range(-n, n, step):
        j = idx + k
        if j.min() < 0 or j.max() >= n or (j.min() <= idx.max() + margin and j.max() >= idx.min() - margin):
            continue
        q = np.zeros(n)
        q[j] = p[idx]
        M = np.column_stack([design(T, p), q])
        out.append(np.linalg.lstsq(M, y, rcond=None)[0][4])
    out = np.array(out)
    return (np.std(out) if len(out) > 3 else np.nan), len(out)


fs = sorted(glob.glob(str(D/f'full_{LAB}_*-seg*.npz')))
parts = [np.load(f) for f in fs]


def cat(k):
    return np.concatenate([q[k] for q in parts])


hdr = json.loads(str(parts[0]['header']))
BAND, BIN = int(parts[0]['band']), int(parts[0]['block'])
blk, bgblk = cat('blk'), cat('bgblk')
intq, intbg, inum = cat('intq'), cat('intbg'), cat('int_num')
T, first_int = cat('mid_time'), cat('first_int')
nb, ng, ny, nx = blk.shape
nint = len(inum)
cols = np.arange(nx)
log(f"{LAB}: {hdr['TARGPROP']} {hdr['DATE-OBS']}, program {hdr['PROGRAM']} obs {hdr['OBSERVTN']}, {nint} "
    f"integrations in {len(fs)} segments, {nb} blocks of {BIN}, superbias "
    f"{json.loads(str(parts[0]['references']))['superbias']}")

# ---------------------------------------------------------------- lit, faint and unlit bands
Y = blk - bgblk[:, :, None, :]                       # the pipeline's quantity, block means
light = np.median(Y[:, -1] - Y[:, 0], 0)             # DN gained after group 1, per pixel
colL = np.percentile(light[8:24], 85, axis=0)
GA = (Y[:, 1] - Y[:, 0])[:, TR].sum(1)               # lit columns' group-2 gain, for the transit shape
del Y, blk, bgblk
bands = np.arange(nx//BAND)
bmax = np.array([colL[b*BAND:(b + 1)*BAND].max() for b in bands])
UB = bands[bmax < LIGHT_MAX]
FB = bands[bmax < FAINT_MAX]
mid = bands[np.argmax(bmax)]
log('\nLight gained after group 1 (85th percentile over rows 8-23), DN per pixel, brightest column of each band of 16:')
log('  ' + ' '.join(f'{v:.0f}' for v in bmax))
log(f'  unlit bands (< {LIGHT_MAX:g} DN): {UB.tolist()} ({len(UB)*BAND} columns); faint and unlit (< {FAINT_MAX:g} DN): '
    f'{FB.tolist()} ({len(FB)*BAND} columns)')

# ---------------------------------------------------------------- per integration
ib = np.searchsorted(inum, first_int + 1)            # index of each block's first integration
assert np.all(inum[ib] == first_int + 1)


def levels(bsel, q=0, sub_light=False):
    """(nint, rows, bands): band-median level of each row minus the band's background-row median per column.
    q = 0: X1 - SB (reset level); q = 1: X2 - X1 (control). sub_light: minus (Xlast - X1)/(ng - 1)."""
    cc = np.concatenate([np.arange(b*BAND, (b + 1)*BAND) for b in bsel])
    bgc = intbg[:, 0, cc] if q == 0 else intbg[:, 1, cc] - intbg[:, 0, cc]
    L = intq[:, q][:, :, bsel] - bgc.reshape(nint, len(bsel), BAND).mean(2)[:, None, :]
    if sub_light:
        L3 = intq[:, 2][:, :, bsel]
        L = L - (L3 - np.median(L3[:, BG], axis=1, keepdims=True))/(ng - 1)
    return L


# whole-row events and the first integration, from the unlit bands
# reference bands: the unlit ones; when there are none (WASP-39), the faint ones with the light taken out
RB, RS = (UB, False) if len(UB) else (FB, True)
RNAME = 'unlit' if len(UB) else 'faint (light out; no unlit bands)'
row_u = levels(RB, 0, RS).mean(2)
dev = row_u - np.median(row_u, 0)
sr = rstd(dev, 0)
ev = np.argwhere(np.abs(dev) > 6*sr)
bad = np.zeros(nint, bool)
bad[0] = True
if len(ev):
    bad[np.unique(ev[:, 0])] = True
bad |= np.r_[False, bad[:-1]] | np.r_[bad[1:], False]          # and their neighbours
goodb = np.array([not bad[i:i + BIN].any() for i in ib])
row2_u = levels(RB, 1, RS).mean(2)
log(f'\nWhole-row events (a row more than 6 sigma from its median in the {RNAME} bands; sigma {np.median(sr):.1f} DN per '
    f'pixel): {len(ev)} row-integrations in {len(np.unique(ev[:, 0])) if len(ev) else 0} integrations; left out with '
    f'their neighbours and the first integration: {bad.sum()} integrations, {(~goodb).sum()} blocks')
for i in (np.unique(ev[:, 0]) if len(ev) else []):
    rr = ev[ev[:, 0] == i, 1]
    log(f'  integration {inum[i]:5d}: rows {str(rr.tolist()):12s} group 1 {str(dev[i, rr].round(0).tolist()):18s} DN, '
        f'group-2 gain {(row2_u[i, rr] - np.median(row2_u[:, rr], 0)).round(1).tolist()}')


def trace(L):
    """Trace column sum per integration (bands averaged), bad integrations NaN."""
    s = L[:, TR].sum(1).mean(-1)
    s[bad] = np.nan
    return s


def toblk(s):
    return np.stack([np.nanmean(s[i:i + BIN], 0) for i in ib])


p = shape(T, GA, cols)
th = (T - T.min())*24
intr = p > 0.05
log(f'\nTransit shape from lit group-2 gains: in transit {intr.sum()} of {nb} blocks '
    f'({th[intr].min():.2f}-{th[intr].max():.2f} h of {th.max():.2f} h)')

Lu = levels(RB, 0, RS)
log(f'\nStatic level of the {RNAME} bands against the superbias (mean over the visit):')
par = np.nanmean(Lu[~bad][:, TR[TR % 2 == 1]]) - np.nanmean(Lu[~bad][:, TR[TR % 2 == 0]])
log(f'  trace column sum {np.nanmean(trace(Lu)):+.1f} DN per column; odd minus even rows 11-19 {par:+.2f} DN per pixel')
Su_i = trace(Lu)
log(f'  first integration {Lu[0, TR].sum(0).mean() - np.nanmedian(Su_i[1:200]):+.1f} DN per column from the next 200')

# ---------------------------------------------------------------- estimators
left, right = FB[FB < mid], FB[FB > mid]
est = {'unlit': (UB, False), 'faint+unlit, light out': (FB, True), '  left side': (left, True),
       '  right side': (right, True), '  half A (even bands)': (FB[0::2], True),
       '  half B (odd bands)': (FB[1::2], True), 'unlit, light out': (UB, True),
       'faint only, light out': (np.setdiff1d(FB, UB), True), 'faint only, light left in': (np.setdiff1d(FB, UB), False)}
for b in FB:
    est[f'  band {b:2d} ({b*BAND}-{b*BAND + BAND - 1}), light out'] = (np.array([b]), True)
ser = {k: trace(levels(b, 0, s)) for k, (b, s) in est.items() if len(b)}
ctl = {'control, faint+unlit: group-2 gain, light out': trace(levels(FB, 1, True))}
if len(UB):
    ctl['control, unlit: group-2 gain'] = trace(levels(UB, 1))

log('\nNoise of the trace column sum S (DN per column):')
for k in [q for q in ('unlit', 'faint+unlit, light out') if q in ser]:
    s = ser[k]
    hp = s - np.array([np.nanmedian(s[max(i - 25, 0):i + 26]) for i in range(nint)])
    log(f'  {k:24s}: per integration rms {np.nanstd(s):5.1f}, high-passed {rstd(hp):5.1f}; in blocks rms '
        f'{np.std(toblk(s)[goodb]):5.2f}; slow part (+-10-block mean) rms '
        f'{np.std(np.convolve(toblk(s)[goodb] - np.mean(toblk(s)[goodb]), np.ones(21)/21, "valid")):.2f}')
a, b_ = ser['  half A (even bands)'], ser['  half B (odd bands)']
m = ~bad
c = np.cov(a[m], b_[m])
ab, bb = toblk(a)[goodb], toblk(b_)[goodb]
cb = np.cov(ab, bb)
log(f'  faint+unlit, two halves: per integration common rms {np.sqrt(max(c[0, 1], 0)):.1f}, noise of the average '
    f'{np.sqrt(np.var(a[m] - b_[m])/4):.1f}; in blocks common {np.sqrt(max(cb[0, 1], 0)):.2f}, noise '
    f'{np.sqrt(np.var(ab - bb)/4):.2f}')

need = NEED.get(LAB, np.nan)
log(f'\nChange in transit, A (DN per column; S = quadratic + A p), {goodb.sum()} blocks; needed by group 1\'s depth '
    f'{need:+.1f}')
res = {}
for k, s in list(ser.items()) + list(ctl.items()):
    y = toblk(s)[goodb]
    A, e, _ = fitA(y, T[goodb], p[goodb])
    er, nsh = red_error(y, T[goodb], p[goodb])
    res[k] = (A, e, er)
    log(f'  {k:46s}: A {A:+6.2f} +- {e:.2f} (white) +- {er:.2f} (red, {nsh} shifted fits)')

log('\nPer row (faint+unlit, light out), relative to the background rows, DN per pixel: change in transit A, '
    'slow rms; static level from the unlit bands')
Lf = levels(FB, 0, True).mean(2)
Lf[bad] = np.nan
rowb = toblk(Lf)[goodb]
Ar, er_ = fitA(rowb, T[goodb], p[goodb])[:2]
slow = np.array([np.std(np.convolve(rowb[:, j] - rowb[:, j].mean(), np.ones(21)/21, 'valid')) for j in range(ny)])
stat = np.nanmean(np.where(bad[:, None], np.nan, Lu.mean(2)), 0)
for j in range(ny):
    log(f'  row {j:2d}: A {Ar[j]:+5.2f} +- {er_[j]:.2f}  slow {slow[j]:.2f}  static {stat[j]:+7.2f}'
        + ('  (trace)' if j in TR else '  (background)' if j in BG else ''))
(D/f'sci_reset_level_{LAB}.txt').write_text('\n'.join(lines) + '\n')
Lu_row = Lu.mean(2)
Lu_row[bad] = np.nan
np.savez(D/f'reset_rows_{LAB}.npz', T=T, p=p, goodb=goodb, beta_faint=toblk(Lf), beta_unlit=toblk(Lu_row) if len(UB) else np.full((nb, ny), np.nan), FB=FB,
         UB=UB, A_rows=Ar, A_faint=np.array(res['faint+unlit, light out']), A_unlit=np.array(res.get('unlit', (np.nan,)*3)),
         A_control=np.array(res['control, faint+unlit: group-2 gain, light out']))

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 4, figsize=(19, 4.6), gridspec_kw=dict(width_ratios=[2.3, 1, 1.1, 1]))
tg, pg = th[goodb], p[goodb]
k = 10
y0 = toblk(ser['faint+unlit, light out'])[goodb]
y0 = y0 - np.median(y0)
ax[0].plot(tg, y0, '.', ms=2, c='0.6', label=f'faint+unlit ({len(FB)*BAND} columns), blocks of {BIN}')
ax[0].plot(tg[k//2:-k//2 + 1], np.convolve(y0, np.ones(k)/k, 'valid'), c='k', lw=1.2, label=f'mean of {k} blocks')
A, e, er = res['faint+unlit, light out']
M = design(T[goodb], pg)
cc_, *_ = np.linalg.lstsq(M, y0, rcond=None)
base = M[:, :3] @ cc_[:3]
ax[0].plot(tg, base + A*pg, c='C0', lw=1.5, label=f'fit: A = {A:+.1f} +- {np.nanmax([e, er]):.1f} DN per column')
if np.isfinite(need):
    ax[0].plot(tg, base + need*pg, c='C3', lw=1.5, ls='--', label=f"needed by group 1's depth: {need:+.1f}")
s2 = toblk(ctl['control, faint+unlit: group-2 gain, light out'])[goodb]
s2 = s2 - np.median(s2) - 10
ax[0].plot(tg, s2, '.', ms=2, c='C2', alpha=0.5)
ax[0].plot(tg[k//2:-k//2 + 1], np.convolve(s2, np.ones(k)/k, 'valid'), c='C2', lw=1,
           label='control: group-2 gain, light out (-10)')
lo, hi = np.percentile(np.r_[y0, s2], [0.5, 99.5])
ax[0].fill_between(tg, lo - 3, hi + 3, where=pg > 0.05, color='C1', alpha=0.12, lw=0, label='in transit')
ax[0].set_ylim(lo - 3, hi + 3)
ax[0].set_xlabel('time (h)')
ax[0].set_ylabel('group-1 trace column sum minus median (DN per column)')
ax[0].set_title(f'{LAB}: reset level where there is (almost) no light', fontsize=10)
ax[0].legend(fontsize=7, loc='lower left', ncol=2)
ax[1].errorbar(np.arange(ny), Ar, er_, fmt='o', ms=3, c='C0', label='change in transit A')
ax[1].plot(np.arange(ny), slow, 's', ms=3, c='C1', label='slow drift (rms of 21-block mean)')
ax[1].axvspan(10.5, 19.5, color='0.9', zorder=0)
ax[1].axhline(0, c='0.5', lw=0.6)
if np.isfinite(need):
    ax[1].axhline(need/len(TR), c='C3', ls='--', lw=1, label='needed, spread over 9 rows')
ax[1].set_xlabel('row (grey: trace rows 11-19)')
ax[1].set_ylabel('DN per pixel')
ax[1].set_title('per row, minus the background rows', fontsize=10)
ax[1].legend(fontsize=7)
ax[2].semilogy(cols, np.clip(colL, 0.1, None), c='k', lw=0.8)
for b in FB:
    ax[2].axvspan(b*BAND, (b + 1)*BAND, color='C2' if b in UB else 'C8', alpha=0.2, lw=0)
for v in (LIGHT_MAX, FAINT_MAX):
    ax[2].axhline(v, c='C3', ls=':', lw=0.8)
ax[2].set_xlabel('column')
ax[2].set_ylabel('light gained after group 1 (DN per pixel)')
ax[2].set_title('light per column; green unlit, yellow faint', fontsize=10)
n0 = min(100, nint)
im = ax[3].imshow((row_u[:n0] - np.median(row_u, 0)).T, aspect='auto', origin='lower', cmap='RdBu_r',
                  vmin=-300, vmax=300, extent=(inum[0] - 0.5, inum[n0 - 1] + 0.5, -0.5, ny - 0.5))
fig.colorbar(im, ax=ax[3], label='group-1 row level minus median (DN per pixel)')
ax[3].set_xlabel('integration')
ax[3].set_ylabel('row')
ax[3].set_title(f'first {n0} integrations, {RNAME.split(" (")[0]} bands', fontsize=10)
fig.tight_layout()
fig.savefig(DOC/f'sci_reset_level_{LAB}.png', dpi=130)
