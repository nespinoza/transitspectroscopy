"""Is the poor response of the static map due to its crude spill, or to the free pair laws?
Laws fitted to the five visits that never saturate (no spill at all), applied to WASP-39 with its
light map from the first read; response against the data in the reads before hand-off, columns
100-112. WASP-39 reaches charge pairs those visits never sampled, so this tests extrapolation.
"""

import os, sys, json

sys.path.insert(0, 'prism_multi')
os.environ.update(
    PRISM_DATASETS='all',
    PRISM_REFUSAL='exp',
    PRISM_HALO='1',
    PRISM_NGHOST='6',
    PRISM_GHOST_BASE='crds',
    STATIC_SAT='0',
    STATIC_SMOOTH='3',
    PRISM_SPLIT='train',
)
import numpy as np
import jax
import jax.numpy as jnp
import prism_share_model as M
import prism_static_map as S

M.ROOM0 = 1e6
cols = (100, 113)
P = M.prepare('runs/prism_multi', cols)
fit = np.load('runs/prism_multi/static/nonsat.npz')
datasets = tuple(json.loads(str(fit['datasets'])))
prob = S.StaticProblem(P, datasets)
v = prob.unpack(jnp.asarray(fit['theta']))
M.SPLIT = ''
so = M.load_state('runs/prism_multi', *M.OOT['wasp39'])
si = M.load_state('runs/prism_multi', *M.IN_TRANSIT)
c0 = M.COLS[0] - 1
j0, j1 = cols[0] - 1 - c0, cols[1] + 1 - c0
xo, xi = so['x'][..., j0:j1], si['x'][..., j0:j1]
var = so['var'][..., j0:j1] + si['var'][..., j0:j1]
model = jax.jit(lambda lam: prob.recorded(v, lam, 5, 0.0))
lam = jnp.asarray(P['lam']['wasp39'])
for _ in range(6):  # light map: the model matches the first read
    lam = lam * jnp.where(
        model(lam)[0] > 30.0, jnp.asarray(xo[0]) / jnp.maximum(model(lam)[0], 1.0), 1.0
    )
d0 = 0.0225
bins = sorted(set(P['column_bin'][1:-1]))
x0 = np.asarray(model(lam))
J = []
for b in bins:
    m = np.r_[False, P['column_bin'][1:-1] == b, False]
    if b == bins[0]:
        m[0] = True
    if b == bins[-1]:
        m[-1] = True
    J.append((x0 - np.asarray(model(lam * jnp.asarray(1 - d0 * m.astype(float))[None, :]))) / d0)
J = np.stack(J)
zero = np.zeros((1,) + P['shape'])
yi = np.diff(np.r_[zero, xo - xi], axis=0)
Ji = np.diff(np.concatenate([np.zeros((len(bins), 1) + P['shape']), J], 1), axis=1)
r0, c00 = P['r0'], P['c0']
kept = np.load(M.RUNS / 'prism/trunc_groups.npy')[
    r0 : r0 + P['shape'][0], c00 : c00 + P['shape'][1]
]
grp = np.arange(5)[:, None, None] * np.ones((1,) + P['shape'])
rows = np.zeros(P['shape'], bool)
rows[10 - r0 : 21 - r0] = True
use = P['use'][None] * rows[None] * (grp < np.maximum(kept.astype(int), 1)[None])
w = use / var
A = np.einsum('aklm,bklm,klm->ab', Ji, Ji, w)
B = np.einsum('aklm,klm,klm->a', Ji, yi, w)
delta = np.linalg.solve(A, B)
soss = {o: np.load(M.RUNS / f'soss/spectrum_self_ld_order{o}.npz') for o in (1, 2)}
sd = {round(e, 2): q for o in (2, 1) for e, q in zip(soss[o]['edges'][:-1], soss[o]['depth'])}
s = np.array([sd[round(float(P['edges'][b]), 2)] for b in bins])
res = 1e6 * (delta - s)
z = (yi - np.einsum('a,aklm->klm', delta, Ji)) / np.sqrt(var)
Jall = Ji.sum(0)
print('static map, laws from the five non-saturating visits, reads before hand-off:')
print(f'depth - SOSS: mean {res.mean():.0f} rms {res.std():.0f}; depths {np.round(1e6 * delta)}')
print(f'response chi2/obs {np.mean(z[use] ** 2):.1f}, median |z| {np.median(np.abs(z[use])):.2f}')
inc = np.diff(np.r_[zero, xo], axis=0) - np.diff(np.r_[zero, x0], axis=0)
later = use & (grp > 0)
z_abs = inc[later] / np.sqrt(so['var'][..., j0:j1][later])
print(f'absolute (light from the first read only): median |z| {np.median(np.abs(z_abs)):.2f}')
DREF = 22700e-6
for name, m in (('group 0', use & (grp == 0)), ('groups 1+', use & (grp > 0))):
    wm = 1 / var[m]
    ratio = (wm * yi[m] * Jall[m]).sum() / (wm * Jall[m] ** 2).sum() / DREF
    print(f'  {name}: data/model response {ratio:.3f}')
