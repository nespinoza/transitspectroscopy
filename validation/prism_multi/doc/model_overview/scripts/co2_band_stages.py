"""WASP-39 b, 3.7-5.1 um: version 4 depths at three stages (hot pixels left in / replaced / + IPC removed)"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P = 'runs/prism_multi/pipeline'
st = [('pre_red', 'before: hot pixels left in the blocks, columns dropped', '0.65', 'o'),
      ('pre_ipc', 'hot pixels replaced (bad-pixel order fixed)', 'C1', 's'),
      ('', 'hot pixels replaced + their IPC removed', 'C0', 'D')]
fig, ax = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.4]))
D = {}
for k, (d, lab, c, m) in enumerate(st):
    z = np.load(f'{P}/{d + "/" if d else ""}calib/full_wasp39.npz')
    wl, dep = z['wl'], z['depth|zcal']
    sel = (wl > 3.7) & (wl < 5.1)
    D[d] = (wl[sel], dep[sel, 0], 0.5*(dep[sel, 1] + dep[sel, 2]))
    ax[0].errorbar(wl[sel] + (k - 1)*0.004, dep[sel, 0]/1e4, 0.5*(dep[sel, 1] + dep[sel, 2])/1e4, fmt=m, ms=3.5, color=c,
                   lw=0.7, label=lab, mfc='none' if k == 0 else c)
for x, txt in [(4.369, '337-339'), (4.503, '352-354')]:
    ax[0].annotate(txt, (x, 2.01), ha='center', fontsize=8, color='0.3')
ax[0].set_ylabel('transit depth (%)')
ax[0].set_title('WASP-39 b, NIRSpec PRISM (version 4): the CO$_2$ band')
ax[0].legend(fontsize=8, loc='upper right')
w, d0, _ = D['pre_red']
for d, c in [('pre_ipc', 'C1'), ('', 'C0')]:
    ax[1].plot(D[d][0], D[d][1] - d0, 'o', ms=3.5, color=c)
ax[1].axhline(0, color='k', lw=0.5)
ax[1].set_ylabel('change from\nbefore (ppm)')
ax[1].set_xlabel('wavelength (um)')
plt.tight_layout()
plt.savefig(f'{P}/calib/co2_band_stages.png', dpi=130); plt.savefig('prism_multi/doc/model_overview/co2_band_stages.png', dpi=130)
