"""Plot of prism_multi/refpix_levels_check.py: transit depth of WASP-39 with the pipeline's refpix levels minus the
depth with the training levels, through the same charge-response file, before and after the later 1/f removal.
  python prism_multi/doc/model_overview/scripts/refpix_levels_plot.py   (from validation/)
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

z = np.load('runs/prism_multi/pipeline/calib/refpix_levels_check.npz')
o = np.argsort(z['t'])
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(2, 1, figsize=(8.5, 6.5), sharex=True, gridspec_kw=dict(hspace=0.25))
titles = ("Corrected reads as they leave the step (pipeline levels still carry each column's 1/f offset)",
          "After removing each column's background-row median from the corrected reads (the later 1/f step)")
for j, ax in enumerate(axs):
    Lo, Lp = z['light_ours'][j][o], z['light_pipeline'][j][o]
    w = Lo[:, 16:500].sum(1)
    w = w/np.median(w[:len(w)//6])
    d = 1 - np.percentile(w, 5)
    tin, tout = w < 1 - 0.9*d, w > 1 - 0.1*d
    x, y, e = [], [], []
    for c0 in range(16, 280, 44):                                   # columns with peak level above ~5 kDN
        lo, lp = Lo[:, c0:c0 + 44].sum(1), Lp[:, c0:c0 + 44].sum(1)
        r = lp/lo - 1
        y.append(((1 - lp[tin].mean()/lp[tout].mean()) - (1 - lo[tin].mean()/lo[tout].mean()))*1e6)
        e.append(r[tout].std()*np.sqrt(1/tin.sum() + 1/tout.sum())*1e6)
        x.append(c0 + 22)
    ax.axhline(0, color='0.6', lw=0.8)
    ax.errorbar(x, y, e, fmt='o', color='#3b6fb6', ms=5, capsize=2)
    ax.set_title(titles[j], loc='left', fontsize=9)
    ax.set_ylabel('depth, pipeline levels\nminus training levels (ppm)')
axs[1].set_xlabel('subarray column (44-column bins; fainter columns are noisier and not shown)')
fig.savefig('prism_multi/doc/model_overview/refpix_levels_check.png', dpi=140, bbox_inches='tight')
