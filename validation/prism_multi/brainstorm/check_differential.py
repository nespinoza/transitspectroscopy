"""Differential depths with an existing detector fit: y = X_out - X_in (data only) against
J_b = X_model(lam) - X_model(lam dimmed by d0 in bin b): the fit's absolute misfit cancels and only
its response to dimming matters. Weighted least squares per bin on increments.
  python check_differential.py static|stage6|stage2 <fit npz> [kept]
"""

import os, sys, json

sys.path.insert(0, 'prism_multi')
kind, fit = sys.argv[1:3]
only_kept = len(sys.argv) > 3 and sys.argv[3] == 'kept'
os.environ.update(
    PRISM_DATASETS='all',
    PRISM_REFUSAL='exp',
    PRISM_HALO='1',
    PRISM_NGHOST='6',
    PRISM_GHOST_BASE='crds',
)
if kind == 'stage6':
    os.environ.update(
        PRISM_SHARE_POW='6', PRISM_GSHAPE='2', PRISM_GHOST_SCALE='0.02', REDUCED_PIXEL='1'
    )
if kind == 'static':
    os.environ.update(STATIC_SAT='1', STATIC_SMOOTH='3', PRISM_SPLIT='train')
import numpy as np
import jax, jax.numpy as jnp
import prism_share_model as M

M.ROOM0 = 1e6
cols = (100, 113)
P = M.prepare('runs/prism_multi', cols)
if kind == 'static':
    import prism_static_map as S

    d = np.load(fit)
    datasets = tuple(json.loads(str(d['datasets'])))
    prob = S.StaticProblem(P, datasets)
    v = prob.unpack(jnp.asarray(d['theta']))
    i = datasets.index('wasp39')

    def model(lam):
        return prob.recorded(v, lam, 5, v['tau'][i])
elif kind == 'stage6':
    import prism_share_reduced as R

    prob = R.ReducedProblem(P, M.DATASETS)
    v = prob.unpack(jnp.asarray(np.load(fit)['theta']))
    i = M.DATASETS.index('wasp39')
    b, g, full, knee, bloom = prob.physical(v)

    def model(lam):
        return M.simulate(lam, b, g, full, knee, bloom, 5, prob.n_sub['wasp39'], v['tau'][i])
else:
    prob = M.Problem(P, M.DATASETS)
    v = prob.unpack(jnp.asarray(np.load(fit)['theta']))
    i = M.DATASETS.index('wasp39')
    b, g, full, knee, bloom = prob.physical(v)

    def model(lam):
        return M.simulate(lam, b, g, full, knee, bloom, 5, prob.n_sub['wasp39'], v['tau'][i])


model = jax.jit(model)
lam = prob.lam(v, 'wasp39')
# all blocks for the data, whatever the split of the fit
M.SPLIT = ''
so = M.load_state('runs/prism_multi', *M.OOT['wasp39'])
si = M.load_state('runs/prism_multi', *M.IN_TRANSIT)
c0 = M.COLS[0] - 1
j0, j1 = cols[0] - 1 - c0, cols[1] + 1 - c0
xo, xi = so['x'][..., j0:j1], si['x'][..., j0:j1]
vo, vi = so['var'][..., j0:j1], si['var'][..., j0:j1]
d0 = 0.0225
x0 = np.asarray(model(lam))
nc = P['shape'][1]
bins = sorted(set(P['column_bin'][1:-1]))
J = []
for b_ in bins:
    m = np.r_[False, P['column_bin'][1:-1] == b_, False]
    # ring columns dim with their neighbours' bin (nearest)
    if b_ == bins[0]:
        m[0] = True
    if b_ == bins[-1]:
        m[-1] = True
    dim = jnp.asarray(1 - d0 * m.astype(float))[None, :]
    J.append((x0 - np.asarray(model(lam * dim))) / d0)
J = np.stack(J)  # (bins, reads, rows, cols)
all_dim = (x0 - np.asarray(model(lam * (1 - d0)))) / d0
zero = np.zeros((1,) + P['shape'])
y = xo - xi
yinc = np.diff(np.r_[zero, y], axis=0)
Jinc = np.diff(np.concatenate([np.zeros((len(bins), 1) + P['shape']), J], 1), axis=1)
var = vo + vi
use = P['use'][None] * np.ones((5,) + P['shape'], bool)
r0, c00 = P['r0'], P['c0']
if only_kept:
    kept = np.load(M.RUNS / 'prism/trunc_groups.npy')[
        r0 : r0 + P['shape'][0], c00 : c00 + P['shape'][1]
    ].astype(int)
    use = use & (np.arange(1, 6)[:, None, None] <= np.maximum(kept, 1)[None])
rowsel = np.zeros(P['shape'], bool)
rowsel[10 - r0 : 21 - r0] = True
use = use & rowsel[None]
w = use / var
A = np.einsum('aklm,bklm,klm->ab', Jinc, Jinc, w)
B = np.einsum('aklm,klm,klm->a', Jinc, yinc, w)
delta = np.linalg.solve(A, B)
err = np.sqrt(np.diag(np.linalg.inv(A)))
soss = {o: np.load(M.RUNS / f'soss/spectrum_self_ld_order{o}.npz') for o in (1, 2)}
sd = {round(e, 2): q for o in (2, 1) for e, q in zip(soss[o]['edges'][:-1], soss[o]['depth'])}
li, lo = P['lam_cut']['wasp39_in'], P['lam_cut']['wasp39_out']
rows = slice(10 - r0, 21 - r0)
tab = []
for a, b_ in enumerate(bins):
    e = P['edges'][b_]
    m = np.r_[False, P['column_bin'][1:-1] == b_, False]
    tab.append(
        (
            e,
            delta[a] * 1e6,
            err[a] * 1e6,
            (1 - li[rows][:, m].sum() / lo[rows][:, m].sum()) * 1e6,
            sd[round(float(e), 2)] * 1e6,
        )
    )
tab = np.array(tab)
print(kind, 'kept reads only' if only_kept else 'all reads')
print('bin   differential  err   cut   soss')
for r in tab:
    print(f'{r[0]:.2f}  {r[1]:8.0f} {r[2]:5.0f} {r[3]:7.0f} {r[4]:7.0f}')
res = tab[:, 1] - tab[:, 4]
rc = tab[:, 3] - tab[:, 4]
print(
    f'differential - SOSS: mean {res.mean():.0f} rms {res.std():.0f}; cut - SOSS: mean '
        f'{rc.mean():.0f} rms {rc.std():.0f}; differential - cut: mean '
            f'{(tab[:, 1] - tab[:, 3]).mean():.0f} rms {(tab[:, 1] - tab[:, 3]).std():.0f}'
)
# how well does the model's own response predict the data difference, in units of the data noise
ypred = np.einsum('a,aklm->klm', delta, Jinc)
z = (yinc - ypred) / np.sqrt(var)
print(
    'chi2/obs of the differential fit',
    float((z[use] ** 2).mean()),
    'median |z|',
    float(np.median(np.abs(z[use]))),
    'n',
    int(use.sum()),
)
# the same in the absolute fit, for comparison
inc_abs = np.diff(np.r_[zero, xo], axis=0) - np.diff(np.r_[zero, x0], axis=0)
inc_abs[0] -= np.asarray(prob.put(jnp.zeros(prob.shape), 60.0 * v['e_bias_wasp39']))
print(
    'absolute out-of-transit fit: chi2/obs',
    float(((inc_abs / np.sqrt(vo))[use] ** 2).mean()),
    'median |z|',
    float(np.median(np.abs((inc_abs / np.sqrt(vo))[use]))),
)
# per row, group: data vs model fractional response at common dimming
k_rows = range(12, 19)
print(
    'response per read, y/(mean delta) over model J (common dimming), median over columns; '
        'row x read'
)
jm = all_dim
md = float(delta.mean())
for r in k_rows:
    i_ = r - r0
    print(
        r,
        ' '.join(
            f'{np.median(y[k, i_, 1:-1]) / md:9.0f}/{np.median(jm[k, i_, 1:-1]):9.0f}'
            for k in range(5)
        ),
    )
np.savez(
    f'runs/prism_multi/brainstorm/diff_{kind}.npz',
    J=J,
    y=y,
    var=var,
    vo=vo,
    vi=vi,
    xo=xo,
    xi=xi,
    x0=x0,
    all_dim=all_dim,
    use=np.asarray(P['use']),
    full=P['full'],
    r0=r0,
    c0=c00,
    bins=np.array(bins),
    edges=P['edges'],
    column_bin=P['column_bin'],
    kept=np.load(M.RUNS / 'prism/trunc_groups.npy')[
        r0 : r0 + P['shape'][0], c00 : c00 + P['shape'][1]
    ].astype(int),
    soss=np.array([sd[round(float(P['edges'][b]), 2)] for b in bins]),
    cut=tab[:, 3],
)
