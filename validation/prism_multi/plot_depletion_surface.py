"""Pictures of the fitted collecting surface (depletion_model.py): wells, pixel cells and pixel sizes.

For one exposure and group, every pixel p gets the well S_p(y, x) = 2 H(u_p) + (y - y_p)^2 + (x - x_p)^2/A,
A = r (the fitted aspect A_x/A_y; units with A_y = 1), H the fitted depth law (rows). The surface is
S(y, x) = min_p S_p and a point belongs to the pixel with the lowest S_p. Shown:
  1. a 3-D view of the surface S (a well per pixel; charge rolls into the lowest well) over a patch around the trace, depth changes
     exaggerated and drawn with round wells (the fit itself holds column edges fixed);
  2. the cell edges, displacement exaggerated, over the pixel grid;
  3. the pixel size (cell area - 1, %), i.e. the light-collecting area gained (+) or lost (-) at that group;
  4. a cross-section of the wells along the column through the peak, true scale.
Early and late group side by side.
  python prism_multi/plot_depletion_surface.py [exposure] [col0]   (from validation/)
Output: prism_multi/doc/box_conservation/depletion_surface_<exp>.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                       # noqa: E402
import numpy as np                                                    # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import flow_law as FL                                                 # noqa: E402

OUT = Path('runs/prism_multi/diff')
DOC = Path('prism_multi/doc/box_conservation')
SC, NC = 6e4, 3
v = sys.argv[1] if len(sys.argv) > 1 else 'kepler51'
# wells fitted on rows only (joint_wells_ipc.py, 'wells rows only'): the aspect scan of joint_depletion.py prefers
# A_x/A_y -> 0, i.e. column edges that do not move; drawn with A = 0.05
if 'current' in sys.argv:                                             # current model: fill_onset.py filled, 50 kDN
    import joint_shared_law as SL                                     # noqa: E402
    q = np.load(OUT/'fill_onset_filled.npz')['50000|+ onset rows + cols|train']
    a_rows, a_cols = q[SL.C_WR[:3]], np.zeros(3)
    DOC = Path('prism_multi/doc/model_overview')
    sys.argv.remove('current')
else:
    z = np.load(OUT/'joint_wells_ipc.npz')
    q = z[f'q_{list(z["names"]).index("wells rows only")}']
    a_rows, a_cols = q[NC:NC + 3], np.zeros(3)
H = lambda a, u: sum(c*u**(m + 1) for m, c in enumerate(a))           # noqa: E731
A = 0.05
X, _ = FL.levels(v)
ok, F = FL.validity(X, 6)
ng = X.shape[0]
g1 = X[1] - X[0]
colpk = g1[8:22].max(0)
bad = np.zeros(512, bool)
bad[np.clip(np.r_[FL.HOT - 5:FL.HOT + 6] if False else np.concatenate([FL.HOT + d for d in range(-5, 6)]), 0, 511)] = True
bad[:30] = bad[-30:] = True
col0 = int(sys.argv[2]) if len(sys.argv) > 2 else int(np.argmax(np.where(~bad, colpk, 0)))
pk = int(np.argmax(g1[:, col0]))
R0, R1, C0, C1 = pk - 3, pk + 4, col0 - 4, col0 + 5                   # patch (rows, cols) of the 4-27 array
EX = 10                                                               # exaggeration of edge moves in panel 2
SS = 24                                                               # samples per pixel


def surface(k, exag=1.0, Aplot=None):
    Ause = A if Aplot is None else Aplot
    u = 0.5*(X[k + 1] + X[k])/SC                                      # mid-group level, group difference k
    Hp = exag*H(a_rows, u[R0 - 1:R1 + 1, C0 - 1:C1 + 1])              # pad one pixel around the patch
    ys = np.arange(R0 - 0.5, R1 - 0.5, 1/SS) + 0.5/SS
    xs = np.arange(C0 - 0.5, C1 - 0.5, 1/SS) + 0.5/SS
    Y, Xg = np.meshgrid(ys, xs, indexing='ij')
    best = np.full(Y.shape, np.inf)
    lab = np.zeros(Y.shape, int)
    for i, r in enumerate(range(R0 - 1, R1 + 1)):
        for j, c in enumerate(range(C0 - 1, C1 + 1)):
            S = 2*Hp[i, j] + (Y - r)**2 + (Xg - c)**2/Ause
            m = S < best
            best[m] = S[m]
            lab[m] = i*(C1 - C0 + 2) + j
    return ys, xs, best, lab


def sizes(k):
    """Cell area - 1 of each pixel at group difference k (first order: sum of its edges' moves), %."""
    u = 0.5*(X[k + 1] + X[k])/SC
    Hr, Hc = H(a_rows, u), H(a_cols, u)
    s = 0.0
    for dr, dc, h in ((1, 0, Hr), (-1, 0, Hr), (0, 1, Hc), (0, -1, Hc)):
        s = s + (FL.shift(h, dr, dc) - h)
    return s*100


ks = [0, min(int(ok[:, pk, col0].sum()) - 1, ng - 2)]
fig = plt.figure(figsize=(15, 15))
gs = fig.add_gridspec(4, 2, height_ratios=[1.3, 1, 1, 1], hspace=0.35, wspace=0.18)
for j, k in enumerate(ks):
    lev = X[k + 1, pk, col0]
    ys, xs, S, lab = surface(k, EX, Aplot=1.0)
    ax = fig.add_subplot(gs[0, j], projection='3d')
    Yg, Xg = np.meshgrid(ys, xs, indexing='ij')
    ax.plot_surface(Xg, Yg + 4, S, cmap='magma', linewidth=0, rcount=150, ccount=150)
    ax.set_xlabel('column')
    ax.set_ylabel('row')
    ax.set_zlabel('S (potential)')
    ax.view_init(40, -65)
    ax.set_title(f'{v}, group difference {k + 1}: peak at {lev/1e3:.1f} kDN\n3-D collecting surface S: one well per pixel, '
                 f'depth changes x{EX}, drawn round', fontsize=9)
    ys, xs, S, lab = surface(k, EX)
    ax = fig.add_subplot(gs[1, j])
    for r in range(R0, R1 + 1):
        ax.axhline(r - 0.5, color='0.8', lw=0.6)
    for c in range(C0, C1 + 1):
        ax.axvline(c - 0.5, color='0.8', lw=0.6)
    ax.contour(xs, ys, lab, levels=np.arange(lab.max() + 1) + 0.5, colors='k', linewidths=1)
    ax.imshow(X[k + 1, R0:R1, C0:C1]/1e3, extent=(C0 - 0.5, C1 - 0.5, R1 - 0.5, R0 - 0.5), cmap='Greys',
              alpha=0.35, vmin=0, vmax=40)
    ax.set_xlim(C0 - 0.5, C1 - 0.5)
    ax.set_ylim(R1 - 0.5, R0 - 0.5)
    ax.set_yticks(range(R0, R1), [str(r + 4) for r in range(R0, R1)])
    ax.set_title(f'cell edges (black) with moves exaggerated x{EX}; grey grid = nominal pixels; shading = level',
                 fontsize=9)
    sz = sizes(k)[R0:R1, C0:C1]
    ax = fig.add_subplot(gs[2, j])
    lim = max(np.abs(sizes(ks[-1])[R0:R1, C0:C1]).max(), 1e-3)
    im = ax.imshow(sz, extent=(C0 - 0.5, C1 - 0.5, R1 - 0.5, R0 - 0.5), cmap='RdBu_r', vmin=-lim, vmax=lim)
    for (r, c), val in np.ndenumerate(sz):
        ax.text(C0 + c, R0 + r, f'{val:+.2f}', ha='center', va='center', fontsize=7)
    ax.set_yticks(range(R0, R1), [str(r + 4) for r in range(R0, R1)])
    ax.set_title('pixel size: collecting area gained (+) or lost (-), % of a pixel', fontsize=9)
    ax.set_xlabel('column')
    fig.colorbar(im, ax=ax, fraction=0.03)
    ax = fig.add_subplot(gs[3, j])
    u = 0.5*(X[k + 1] + X[k])/SC
    yy = np.linspace(R0 - 1, R1, 600)
    env = np.full(yy.shape, np.inf)
    for r in range(R0 - 1, R1 + 1):
        Sr = 2*H(a_rows, u[r, col0]) + (yy - r)**2
        Sr0 = (yy - r)**2
        m = np.abs(yy - r) <= 1.0
        ax.plot(yy[m] + 4, Sr0[m], color='0.75', lw=0.8, ls=':')
        ax.plot(yy[m] + 4, Sr[m], color='tab:purple', lw=0.8)
        env = np.minimum(env, Sr)
    ax.plot(yy + 4, env, color='k', lw=1.8, label='collecting surface (deepest well wins)')
    ax.plot([], [], color='0.75', ls=':', label='empty wells')
    ax.plot([], [], color='tab:purple', label='wells at this level')
    for r in range(R0, R1):
        ax.text(r + 4, 0.27, f'{X[k + 1, r, col0]/1e3:.1f}k', ha='center', fontsize=7)
    ax.set_xlim(R0 - 0.5 + 4, R1 - 0.5 + 4)
    ax.set_ylim(-0.02, 0.3)
    ax.set_xlabel('row (cross-section through column %d; numbers: level)' % col0)
    ax.set_ylabel('S (empty well: bottom 0, rim 0.25)')
    ax.legend(fontsize=7, loc='upper right', bbox_to_anchor=(1, 0.88))
    ax.set_title('wells along the column, true scale: a full well is shallower, its rim (the edge) moves in',
                 fontsize=9)
fig.suptitle(f'Collecting surface from the joint fit (one well law for all pixels, rows only; column edges fixed); '
             f'column {col0}, peak row {pk + 4}', y=0.995)
DOC.mkdir(parents=True, exist_ok=True)
fig.savefig(DOC/f'depletion_surface_{v}.png', dpi=100, bbox_inches='tight')
print('saved', DOC/f'depletion_surface_{v}.png', 'aspect', A)
