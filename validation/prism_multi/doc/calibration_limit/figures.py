"""Figures of the calibration-limit note (prism_multi/doc/calibration_limit/calibration_limit.md).
  python prism_multi/doc/calibration_limit/figures.py   (from validation/, PYTHONPATH=prism_multi;
  after make_calibration_limit_ref.py)
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

import flow_law as FL
import saturation_cut as S

DOC = Path('prism_multi/doc/calibration_limit')
CRDS = Path(os.path.expanduser('~/crds_cache/references/jwst/nirspec/jwst_nirspec_saturation_0028.fits'))
OURS = Path('runs/prism_multi/ref/prism_nrs1_calibration_limit.fits')
FIT = np.load('runs/prism_multi/ref/prism_nrs1_calibration_limit_fit.npz')
NO_SAT_CHECK = 2097152
SUB = (958, 990, 1024, 1536)
BLUE, RED, INK = '#3b6fb6', '#d1603d', '0.2'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})

with fits.open(CRDS) as h:
    r0 = int(h[0].header['SUBSTRT2']) - 1
    crds, bias, dq = h['SCI'].data.astype(float), h['BIAS'].data.astype(float), h['DQ'].data
ours = fits.getdata(OURS, 'SCI').astype(float)
clamp, used, f, margin = FIT['clamp'], FIT['used'], float(FIT['factor']), float(FIT['margin'])
nocheck = (dq & NO_SAT_CHECK) != 0
meas = np.isfinite(clamp)
rs, cs = slice(SUB[0] - r0, SUB[1] - r0), slice(SUB[2], SUB[3])
c, k = crds[meas]/1e3, clamp[meas]/1e3
u = used[meas]

# ---- 1. what the clamp is: raw median ramps of pixels that fill ----
vf = FL.visit_files()
z = np.load(S.OUT/'saturation_cut_A.npz')
A, vis = z['A'], list(z['vis'])
best, nflat = None, -1                                              # the visit with most pixels flat at the end
for v in sorted(set(vis[int(i)] for i in A[:, 0])):
    R_, _ = FL.median_ramp(vf[v])
    a_ = A[A[:, 0] == vis.index(v)]
    last = np.array([R_[-1, int(r), int(c_)] - R_[-2, int(r), int(c_)] for _, r, c_, *_ in a_])
    print(f'  {v}: {R_.shape[0]} groups, {len(a_)} full pixels, {(np.abs(last) < 300).sum()} flat (< 300 DN) in the last group')
    if (np.abs(last) < 300).sum() > nflat:
        best, nflat = v, (np.abs(last) < 300).sum()
R, _ = FL.median_ramp(vf[best])
ng = R.shape[0]
_, sb, _ = S.sat_cutout(vf[best][0])
raw = R + sb[None]
a = A[A[:, 0] == vis.index(best)]
last = np.array([R[-1, int(r), int(c_)] - R[-2, int(r), int(c_)] for _, r, c_, *_ in a])
a = a[np.abs(last) < 300]
order = np.argsort(a[:, 4])
pick = a[order[np.linspace(0, len(a) - 1, min(4, len(a))).astype(int)]]
fig, ax = plt.subplots(figsize=(7.2, 4.4))
g = np.arange(1, ng + 1)
cols = plt.get_cmap('viridis')(np.linspace(0.1, 0.85, len(pick)))
for (_, r, cc, _, rc, sat), col in zip(pick, cols):
    r, cc = int(r), int(cc)
    ax.plot(g, raw[:, r, cc]/1e3, 'o-', color=col, ms=4, lw=1.2,
            label=f'row {r + FL.RW[0]}, column {cc}: clamp {rc/1e3:.2f} kDN')
    ax.plot([g[-1] + 0.15, g[-1] + 0.45], [rc/1e3]*2, color=col, lw=2)
nf = np.where(~S.full_mask(FL.bad_fix(R - R[:1] + (R[1] - R[0]))).any(0), raw.max(0), 0)
nf[:, :16] = nf[:, 500:] = 0
r, cc = np.unravel_index(nf.argmax(), nf.shape)
ax.plot(g, raw[:, r, cc]/1e3, 's--', color='0.55', ms=3.5, lw=1, label='a pixel that does not fill (no clamp measured)')
ax.set_xlabel('group')
ax.set_ylabel('raw signal, bias included (kDN)')
ax.set_title(f'Median ramps of pixels that fill ({best}, {ng} groups): the clamp is the level they stop at',
             loc='left', fontsize=9.5)
ax.legend(frameon=False, fontsize=8, loc='lower right')
fig.savefig(DOC/'fig_clamp.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print('clamp figure:', best, ng, 'groups')

# ---- 2. CRDS at the measured pixels ----
fig, axs = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw=dict(wspace=0.22))
bins = np.arange(47, 65.1, 0.2)
ax = axs[0]
ax.hist(c, bins=bins, color=BLUE, alpha=0.85, label=f'CRDS saturation (median {np.median(c):.2f} kDN)')
ax.hist(k, bins=bins, color=INK, histtype='step', lw=1.6, label=f'measured clamp (median {np.median(k):.2f} kDN)')
ax.set_xlabel('raw signal (kDN)')
ax.set_ylabel('pixels per 200 DN')
ax.set_title(f'The {meas.sum()} pixels with a measured clamp', loc='left', fontsize=9.5)
ax.legend(frameon=False, fontsize=8, loc='upper left')
ax = axs[1]
ratio = c/k
ax.hist(ratio, bins=np.arange(0.76, 1.0, 0.002), color=BLUE, alpha=0.85)
ax.axvline(f, color=RED, lw=1.2)
ax.text(f - 0.003, ax.get_ylim()[1]*0.93, f'factor {f:.4f}', color=RED, ha='right', fontsize=8.5)
ax.set_xlabel('CRDS saturation / measured clamp')
ax.set_ylabel('pixels per 0.002')
ax.set_title('Pixel by pixel ratio: a narrow peak and a tail of lower values', loc='left', fontsize=9.5)
fig.savefig(DOC/'fig_crds_hist.png', dpi=150, bbox_inches='tight')
plt.close(fig)

# ---- 3. the regression ----
res = (c - f*k)*1e3
sig = 1.4826*np.median(np.abs(res[u] - np.median(res[u])))
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(wspace=0.22))
ax = axs[0]
ax.plot(k[~u], c[~u], 'o', ms=3.5, color='0.65', label=f'dropped ({(~u).sum()})')
ax.plot(k[u], c[u], 'o', ms=3.8, color=BLUE, label=f'kept in the fit ({u.sum()})')
x = np.array([k.min() - 0.2, k.max() + 0.2])
ax.plot(x, f*x, color=RED, lw=1.3, label=f'CRDS = {f:.4f} × clamp')
ax.plot(x, x, color=INK, lw=0.8, ls=':', label='CRDS = clamp')
ax.set_xlim(x)
ax.set_xlabel('measured clamp (kDN, raw)')
ax.set_ylabel('CRDS saturation (kDN, raw)')
ax.set_title('Line through the origin, fitted to the tightest pixels', loc='left', fontsize=9.5)
ax.legend(frameon=False, fontsize=8, loc='lower right')
ax = axs[1]
b = np.arange(-3000, 1500, 50)
ax.hist(np.clip(res[~u], b[0], b[-1]), bins=b, color='0.65', label='dropped (bar at −3 kDN: all lower pixels)')
ax.hist(res[u], bins=b, color=BLUE, label='kept')
lo, hi = res[u].min(), res[u].max()
ax.axvspan(lo, hi, color=BLUE, alpha=0.08)
ax.set_xlabel(f'CRDS − {f:.4f} × clamp (DN)')
ax.set_ylabel('pixels per 50 DN')
ax.set_title(f'Residuals: kept pixels lie within {lo:+.0f} to {hi:+.0f} DN (scatter {res[u].std():.0f} DN)',
             loc='left', fontsize=9.5)
ax.legend(frameon=False, fontsize=8, loc='upper left')
fig.savefig(DOC/'fig_regression.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print(f'regression: f {f:.5f}; kept {u.sum()} within {lo:.0f}..{hi:.0f} DN, std {res[u].std():.0f}; clip scale {sig:.0f}; '
      f'dropped below {(res[~u] < 0).sum()}, above {(res[~u] > 0).sum()}; dropped residual range {res[~u].min():.0f}..{res[~u].max():.0f}')
for w in (500, 1000):
    print(f'  within +-{w} DN of the line: {np.mean(np.abs(res) < w)*100:.1f} %')
print(f'  more than 1 kDN below: {np.mean(res < -1000)*100:.1f} %; more than 1 kDN above: {np.mean(res > 1000)*100:.1f} %; max above {res.max():.0f}')

# ---- 4. the new file against CRDS ----
fig = plt.figure(figsize=(12, 9.5))
gs = fig.add_gridspec(4, 2, height_ratios=[1.3, 0.8, 0.8, 1.5], hspace=0.6, wspace=0.1)
cm = plt.get_cmap('viridis').copy()
cm.set_bad('0.8')
ext = (0, crds.shape[1], r0, r0 + crds.shape[0])
for j, (a_, t) in enumerate(((crds, 'CRDS saturation (0028): whole file'), (ours, 'Calibration limit (new): whole file'))):
    ax = fig.add_subplot(gs[0, j])
    im = ax.imshow(np.ma.masked_where(nocheck, a_/1e3), origin='lower', aspect='auto', cmap=cm, vmin=56, vmax=64,
                   extent=ext, interpolation='nearest')
    ax.add_patch(plt.Rectangle((SUB[2], SUB[0]), 512, 32, fill=False, ec='w', lw=1.1))
    ax.set_title(t, loc='left', fontsize=9.5)
    ax.set_xlabel('detector column')
    ax.set_ylabel('detector row') if j == 0 else ax.set_yticklabels([])
ext2 = (SUB[2], SUB[3], 0, 32)
for j, (a_, t) in enumerate(((crds, 'CRDS saturation: SUB512 window'), (ours, 'Calibration limit (new): SUB512 window'))):
    ax = fig.add_subplot(gs[1, j])
    ax.imshow(np.ma.masked_where(nocheck[rs, cs], a_[rs, cs]/1e3), origin='lower', aspect='auto', cmap=cm, vmin=56,
              vmax=64, extent=ext2, interpolation='nearest')
    ax.set_title(t, loc='left', fontsize=9.5)
    ax.set_xlabel('detector column')
    ax.set_ylabel('subarray row') if j == 0 else ax.set_yticklabels([])
fig.colorbar(im, cax=fig.add_axes([0.915, 0.56, 0.012, 0.31]), label='threshold (kDN, raw)', extend='both')
ax = fig.add_subplot(gs[2, :])
cd = plt.get_cmap('RdBu_r').copy()
cd.set_bad('0.8')
im2 = ax.imshow(np.ma.masked_where(nocheck[rs, cs], (ours - crds)[rs, cs]/1e3), origin='lower', aspect='auto', cmap=cd,
                vmin=-2, vmax=2, extent=ext2, interpolation='nearest')
ax.set_title('New minus CRDS: SUB512 window (red: the new limit is higher; grey: CRDS makes no saturation check)',
             loc='left', fontsize=9.5)
ax.set_xlabel('detector column')
ax.set_ylabel('subarray row')
fig.colorbar(im2, cax=fig.add_axes([0.915, 0.405, 0.012, 0.09]), label='kDN', extend='both')
ax = fig.add_subplot(gs[3, :])
ok = ~nocheck[rs, cs]
bins = np.arange(50, 65.6, 0.1)
ax.hist(crds[rs, cs][ok]/1e3, bins=bins, color=BLUE, alpha=0.8, label='CRDS saturation')
ax.hist(ours[rs, cs][ok]/1e3, bins=bins, color=RED, alpha=0.8, label='Calibration limit (new)')
ax.axvline(63.535, color=INK, lw=0.8, ls=':')
ax.text(63.6, ax.get_ylim()[1]*0.9, 'ADC range\n− 2 kDN', fontsize=8)
ax.set_xlabel('threshold (kDN, raw)')
ax.set_ylabel('pixels per 100 DN')
ax.set_title(f'SUB512 window: the {ok.sum()} pixels with a saturation check', loc='left', fontsize=9.5)
ax.legend(frameon=False, loc='upper left')
fig.savefig(DOC/'fig_new_vs_crds.png', dpi=140, bbox_inches='tight')
plt.close(fig)
w = (ours - crds)[rs, cs][ok]
print('SUB512: new p1/5/50/95/99', np.round(np.percentile(ours[rs, cs][ok], [1, 5, 50, 95, 99])), '; new - CRDS p1/5/50/95/99',
      np.round(np.percentile(w, [1, 5, 50, 95, 99])), f'; new higher in {np.mean(w > 0)*100:.1f} %; capped by ADC: {(ours[rs, cs][ok] >= 63534).sum()}')

# ---- 5. the low band of the CRDS file ----
wmap = np.where(nocheck, np.nan, crds - bias)
fig, axs = plt.subplots(2, 1, figsize=(11, 6), gridspec_kw=dict(height_ratios=[1.1, 1], hspace=0.45))
ax = axs[0]
im = ax.imshow(wmap/1e3, origin='lower', aspect='auto', cmap=cm, vmin=50, vmax=57, extent=ext, interpolation='nearest')
ax.add_patch(plt.Rectangle((SUB[2], SUB[0]), 512, 32, fill=False, ec='w', lw=1.1))
ax.text(SUB[2] + 256, SUB[1] + 5, 'SUB512', color='w', ha='center', fontsize=8)
rr, cc = np.where(meas)
ax.plot(cc, rr + r0, '.', ms=1, color='r')
ax.set_xlabel('detector column')
ax.set_ylabel('detector row')
ax.set_title('CRDS saturation minus its own bias extension (red: the pixels with measured clamps)', loc='left', fontsize=9.5)
fig.colorbar(im, ax=ax, pad=0.01, label='kDN', extend='both')
ax = axs[1]
rows = np.arange(crds.shape[0]) + r0
with np.errstate(all='ignore'):
    import warnings
    warnings.simplefilter('ignore')
    ax.plot(rows, np.nanmedian(wmap[:, 1024:1536], axis=1)/1e3, color=BLUE, lw=1.2, label='columns 1024–1535')
    ax.plot(rows, np.nanmedian(wmap[:, :768], axis=1)/1e3, color='0.5', lw=1.2, label='columns 0–767')
    inb = np.nanmedian(wmap[66:92, 1024:1536]); outb = np.nanmedian(np.r_[wmap[8:50, 1024:1536], wmap[104:250, 1024:1536]])
ax.axvspan(SUB[0], SUB[1], color='0.92', zorder=0)
ax.text(SUB[0] + 16, ax.get_ylim()[0] + 0.1, 'SUB512 rows', ha='center', fontsize=8)
ax.set_xlabel('detector row')
ax.set_ylabel('median over columns (kDN)')
ax.set_title(f'Row profile: the band is {(outb - inb)/1e3:.1f} kDN lower than the rows around it', loc='left', fontsize=9.5)
ax.legend(frameon=False, fontsize=8, loc='lower right')
fig.savefig(DOC/'fig_crds_band.png', dpi=140, bbox_inches='tight')
print(f'band: in {inb:.0f}, out {outb:.0f}, diff {outb - inb:.0f}')
