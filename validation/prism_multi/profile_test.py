"""Is one incoming profile shared by all visits? Optics-only test on the light maps of a pixel_phys.py fit.

The light map F_v(i) of a fit (light per group a pixel would collect with nothing moving, sharing
removed by the fit) should be the incoming flux integrated over the pixel at rest, times its flat field:

  F_v(i) = Q_i A_v(col) int_{row - 1/2}^{row + 1/2} P(y - y0_v(col); col) dy / int P

Variants, each fitted to the 15 training maps plus the held-out WASP-39 and TRAPPIST-1 maps:
  A  shared P, linear trace per visit, flat field Q (prior 3%)        (the assumption of pixel_incoming.py)
  B  A + a width factor per visit (focus): P((y - y0)/w_v)/w_v
  C  A without a flat field (Q = 1)
  D  a free P for every visit (upper bound: how well pixel-integrated profiles can do at all)
Misfit in units of the noise of a light value, sigma = sqrt(9 + 0.8 F/1.4) DN (median of 200 integrations).
  python prism_multi/profile_test.py [phys tag]   (from validation/; default L1)
Output: runs/prism_multi/pixel/profile_test.txt, prism_multi/doc/pixel/profile_test.png
"""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from scipy.optimize import minimize

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

jax.config.update('jax_enable_x64', True)
TAG = sys.argv[1] if len(sys.argv) > 1 else 'L1'
OUT = Path('runs/prism_multi/pixel')
z = np.load(OUT/f'phys_{TAG}.npz')
rows, cols, x = z['rows'], z['cols'], z['x']
NR, NC, NH = len(rows), len(cols), len(z['h'])
TRAIN = [str(k) for k in z['train']]
MAPS = {}
o = NH + NR*NC
for k in TRAIN:
    MAPS[k] = np.exp(x[o:o + NR*NC]).reshape(NR, NC)
    o += NR*NC
MAPS['wasp39'] = z['test_light']
t1 = OUT/f'phys_t1{TAG}.npz'
if t1.exists():
    MAPS['trappist1new'] = np.load(t1)['test_light']
VIS = list(MAPS)
NV = len(VIS)
F = jnp.asarray(np.stack([MAPS[k] for k in VIS]))                 # (visits, rows, columns)
SIG = jnp.sqrt(9 + 0.8*F/1.4)
DY = 0.02
YF = np.arange(rows[0] - 0.5, rows[-1] + 0.5 + 1e-9, DY)
EDGES = np.asarray(rows, float)[:, None] + np.array([-0.5, 0.5])[None]
UK = np.arange(-8., 10.5 + 1e-9, 0.25)
NU = len(UK)
XC = (np.asarray(cols, float) - cols.mean())/(np.ptp(cols)/2)
YFj, UKj, XCj = jnp.asarray(YF), jnp.asarray(UK), jnp.asarray(XC)
ie0 = jnp.asarray(np.searchsorted(YF, EDGES[:, 0] - 1e-9))
ie1 = jnp.asarray(np.searchsorted(YF, EDGES[:, 1] - 1e-9))


def pixel_light(logP, A, y0, w):
    """Incoming flux integrated over each pixel at rest, (rows, columns), total A per column."""
    P = jnp.exp(logP)
    u = (YFj[:, None] - y0[None])/w
    phi = jax.vmap(lambda uc, Pc: jnp.interp(uc, UKj, Pc), in_axes=(1, 0), out_axes=1)(u, P)/w
    cum = jnp.concatenate([jnp.zeros((1, NC)), jnp.cumsum(0.5*(phi[1:] + phi[:-1])*DY, 0)])
    pix = cum[ie1] - cum[ie0]
    return pix/cum[-1:]*A[None]


def unpack(v, var):
    i = 0
    if var == 'D':
        lp = v[:NV*NC*NU].reshape(NV, NC, NU)
        i = NV*NC*NU
    else:
        lp = v[:NC*NU].reshape(NC, NU)
        i = NC*NU
    la = v[i:i + NV*NC].reshape(NV, NC)
    i += NV*NC
    tc = v[i:i + NV*2].reshape(NV, 2)
    i += NV*2
    lw = v[i:i + NV] if var == 'B' else jnp.zeros(NV)
    i += NV if var == 'B' else 0
    qf = v[i:i + NR*NC].reshape(NR, NC) if var != 'C' else jnp.zeros((NR, NC))
    return lp, la, tc, lw, qf


def model(v, var):
    lp, la, tc, lw, qf = unpack(v, var)
    out = []
    for k in range(NV):
        P = lp[k] if var == 'D' else lp
        out.append(jnp.exp(qf)*pixel_light(P, jnp.exp(la[k]), tc[k, 0] + tc[k, 1]*XCj, jnp.exp(lw[k])))
    return jnp.stack(out)


def loss(v, var):
    lp, la, tc, lw, qf = unpack(v, var)
    r = (model(v, var) - F)/SIG
    lps = lp if var == 'D' else lp[None]
    d2u = lps[..., 2:] - 2*lps[..., 1:-1] + lps[..., :-2]
    d1x = lps[:, 1:] - lps[:, :-1]
    P = jnp.exp(lps)
    cen = (P @ UKj)/P.sum(-1)
    return (jnp.sum(16*(jnp.sqrt(1 + (r/4)**2) - 1)) + 0.5*jnp.sum((d2u/0.25)**2) + 0.5*jnp.sum((d1x/0.05)**2)
            + 0.5*jnp.sum((cen/0.01)**2) + 0.5*jnp.sum((qf/0.03)**2) + 0.5*jnp.sum((lw/0.1)**2))


# start: the trace from centroids, the profile from the maps stacked at their trace
def centroid_trace(m):
    r = np.asarray(rows, float)
    c = []
    for j in range(NC):
        k = int(np.argmax(m[:, j]))
        s_ = slice(max(k - 3, 0), k + 4)
        c.append(np.sum(r[s_]*m[s_, j])/np.sum(m[s_, j]))
    return np.polynomial.polynomial.polyfit(XC, np.array(c), 1)


TC0 = np.stack([centroid_trace(MAPS[k]) for k in VIS])
LP0 = np.zeros((NC, NU))
for j in range(NC):
    u_, v_ = [], []
    for kk, k in enumerate(VIS):
        y0 = TC0[kk, 0] + TC0[kk, 1]*XC[j]
        u_ += list(np.asarray(rows, float) - y0)
        v_ += list(MAPS[k][:, j]/MAPS[k][:, j].sum())
    u_, v_ = np.array(u_), np.array(v_)
    s = np.argsort(u_)
    LP0[j] = np.log(np.maximum(np.interp(UK, u_[s], v_[s]), 1e-5))
LA0 = np.log(np.stack([MAPS[k].sum(0) for k in VIS]))
res = {}
for var in ('A', 'B', 'C', 'D'):
    v0 = np.r_[(np.tile(LP0, (NV, 1, 1)) if var == 'D' else LP0).ravel(), LA0.ravel(), TC0.ravel(),
               np.zeros(NV) if var == 'B' else [], np.zeros(NR*NC) if var != 'C' else []]
    vg = jax.jit(jax.value_and_grad(lambda v: loss(v, var)))
    r = minimize(lambda v: tuple(np.asarray(q, float) for q in vg(jnp.asarray(v))), v0, jac=True,
                 method='L-BFGS-B', options=dict(maxiter=6000, maxfun=12000))
    M = np.asarray(model(jnp.asarray(r.x), var))
    res[var] = dict(v=r.x, M=M, nit=r.nit, msg=r.message, fun=r.fun)
    print(var, r.nit, r.message, f'{r.fun:.0f}', flush=True)

Fn, Sn = np.asarray(F), np.asarray(SIG)
core = (np.abs(np.asarray(rows)[:, None] - 15) <= 2) & np.ones((NR, NC), bool)
wing = ~core & (Fn.max(0) > 300)
lines = [f'light maps of phys_{TAG} ({NV} visits: {", ".join(VIS)}), rows {rows[0]}-{rows[-1]}, columns {cols[0]}-{cols[-1]}',
         'misfit of the light per pixel: median |model - map| in % and in noise units, core rows 13-17 and wings',
         f'  {"variant":44s} {"loss":>9s} {"core %":>7s} {"core sig":>8s} {"wing %":>7s} {"wing sig":>8s} {"flat spread":>11s}']
NAMES = {'A': 'A shared profile, trace, flat', 'B': 'B + width per visit', 'C': 'C no flat field',
         'D': 'D free profile per visit (bound)'}
for var in res:
    M = res[var]['M']
    d = M - Fn
    q = np.asarray(unpack(jnp.asarray(res[var]['v']), var)[4])
    lines.append(f'  {NAMES[var]:44s} {res[var]["fun"]:9.0f} {np.median(np.abs(d/Fn)[:, core])*100:7.2f} '
                 f'{np.median(np.abs(d/Sn)[:, core]):8.1f} {np.median(np.abs(d/Fn)[:, wing])*100:7.2f} '
                 f'{np.median(np.abs(d/Sn)[:, wing]):8.1f} {np.std(q)*100:10.2f}%')
lines.append('\nper visit, variant A and B: median |model - map| in the core rows (%), and the fitted width factor (B)')
lw = np.exp(np.asarray(unpack(jnp.asarray(res['B']['v']), 'B')[3]))
for kk, k in enumerate(VIS):
    lines.append(f'  {k:14s} A {np.median(np.abs((res["A"]["M"] - Fn)/Fn)[kk][core])*100:6.2f}%   '
                 f'B {np.median(np.abs((res["B"]["M"] - Fn)/Fn)[kk][core])*100:6.2f}%  width x{lw[kk]:.3f}   '
                 f'D {np.median(np.abs((res["D"]["M"] - Fn)/Fn)[kk][core])*100:6.2f}%')
txt = '\n'.join(lines)
print(txt)
(OUT/'profile_test.txt').write_text(txt + '\n')

# plot: residual maps in % for a few visits, variants A and D
show = [k for k in ('trappist1a', 'hats72', 'kepler51', 'toi4010c', 'wasp39', 'trappist1new') if k in VIS]
fig, ax = plt.subplots(len(show), 2, figsize=(11, 1.9*len(show)), sharex=True, sharey=True)
ext = [cols[0] - 0.5, cols[-1] + 0.5, rows[-1] + 0.5, rows[0] - 0.5]
for q_, k in enumerate(show):
    kk = VIS.index(k)
    for c_, var in enumerate(('A', 'D')):
        a = ax[q_, c_]
        im = a.imshow(((res[var]['M'][kk] - Fn[kk])/Fn[kk])*100, cmap='RdBu_r', vmin=-5, vmax=5, aspect='auto',
                      extent=ext, interpolation='nearest')
        a.set_title(f'{k}: {NAMES[var]}', fontsize=9, loc='left')
        if c_ == 0:
            a.set_ylabel('row')
for a in ax[-1]:
    a.set_xlabel('column')
fig.colorbar(im, ax=ax, pad=0.01, label='model - map (%)', shrink=0.6)
fig.suptitle('Light per pixel (sharing removed): shared incoming profile (left) against a free profile per visit (right)',
             fontsize=11, y=0.995)
o = Path('prism_multi/doc/pixel/profile_test.png')
fig.savefig(o, dpi=110, bbox_inches='tight')
print('saved', o)
