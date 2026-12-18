"""Response curve as applied now (M2 on recorded levels, + per-pixel f_p spread) vs the 9 December near-fill curve and CRDS"""
import sys; sys.path.insert(0, 'prism_multi')
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import transit_test_bestmodel as TB, spill_flag_test as SF, flag_pipeline_pixel as PX, crds_compare as CC
old = np.load('runs/prism_multi/diff/fill_onset_filled.npz')['50000|+ onset rows + cols|train'][:6]
xx = np.linspace(500, 50e3, 100)
a, cap = PX.fpix('0.003')
lm = np.load(PX.FPIX)['lmax|0.003'].reshape(24, 512)
tr = lm > 0
fp = np.array([(a[tr]*np.maximum(np.minimum(x, cap[tr])[:, None] - PX.KN[None], 0)/1e4).sum(1) for x in xx])   # (nx, npix)
inside = np.array([x <= lm[tr] for x in xx])
lo = np.array([np.percentile(f[m], 5) if m.sum() > 20 else np.nan for f, m in zip(fp, inside)])
hi = np.array([np.percentile(f[m], 95) if m.sum() > 20 else np.nan for f, m in zip(fp, inside)])
n = inside.sum(1)
cube = np.broadcast_to(xx[:, None, None], (len(xx), 24, 512)).copy()
q22 = np.median(CC.Q22(cube).reshape(len(xx), -1), 1)/xx
cm2 = TB.curve([float(c) for c in SF.TH_M2[:6]], xx)
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.fill_between(xx/1e3, 100*(cm2 + lo), 100*(cm2 + hi), color='#e07b39', alpha=0.22, lw=0, label='+ each pixel\'s own term f$_p$, 5-95 % of trained pixels')
ax.plot(xx/1e3, 100*cm2, color='#e07b39', lw=2.3, label='shared curve now (M2, recorded levels, to 50 kDN)')
ax.plot(xx/1e3, 100*TB.curve(list(old), xx), color='#1f4e9c', lw=1.5, ls='-.', label='9 December near-fill curve (rebuilt levels)')
ax.plot(xx/1e3, 100*q22, '--', color='#7fa6dd', lw=1.5, label='CRDS 0022 (pipeline default), pixel median')
ax.set_xlabel('level X (kDN)'); ax.set_ylabel('charge not recorded, Q/X - 1 (%)'); ax.set_xlim(0, 51); ax.set_ylim(0, 19)
ax.legend(fontsize=8, frameon=False, loc='upper left'); ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig('prism_multi/doc/model_overview/fig_curve_latest.png', dpi=160)
for x in (10e3, 20e3, 30e3, 40e3, 50e3):
    i = np.argmin(abs(xx - x)); print(f'{x/1e3:.0f} kDN: M2 {100*cm2[i]:.2f}%  old {100*TB.curve(list(old), xx[i]):.2f}%  crds22 {100*q22[i]:.2f}%  f_p 5-95 {100*lo[i]:+.2f} {100*hi[i]:+.2f}  n {n[i]}')
