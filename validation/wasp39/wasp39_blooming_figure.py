"""Where the charge of the filled pixels goes (model-free): raw increments per group, summed
over groups of rows, for columns where row 15 fills and where nothing fills (segment 1 out of
transit, median ramps of wasp39_joint_fit.py's cube).
  python wasp39_blooming_figure.py <cube.npy> <out.png>
"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

cube = np.load(sys.argv[1], mmap_mode='r')
ROW0, COL0 = 9, 40
x = np.concatenate([np.median(cube[1000:5400, :, :, c0:c0 + 40], axis=0)
                    for c0 in range(0, cube.shape[-1], 40)], axis=-1).astype(float)
increments = np.diff(np.concatenate([np.zeros((1,) + x.shape[1:]), x]), axis=0)
GROUPS = {'row 15': [15], 'rows 14, 16': [14, 16], 'rows 12-13, 17-18': [12, 13, 17, 18],
          'rows 10-11, 19-20': [10, 11, 19, 20], 'all rows 9-21': list(range(9, 22))}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
for ax, (title, c0, c1) in zip(axes, (('columns 100-115: row 15 full by group 2-3', 100, 115),
                                      ('columns 66-80: row 15 fills at group 4', 66, 80),
                                      ('columns 150-189: no pixel fills', 150, 189))):
    cs = slice(c0 - COL0, c1 + 1 - COL0)
    total0 = increments[0, :, cs].sum()
    for label, rows in GROUPS.items():
        v = increments[:, [r - ROW0 for r in rows], cs].sum(axis=(1, 2))
        ax.plot(np.arange(5), v/total0, 'o-', label=label,
                lw=2.5 if label.startswith('all') else 1.5,
                color='k' if label.startswith('all') else None)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('group (increment from the previous one; group 0 from the reset)')
    ax.set_xticks(range(5))
    ax.grid(alpha=0.3)
axes[0].set_ylabel('raw increment / total increment of group 0 (all rows)')
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=130)
