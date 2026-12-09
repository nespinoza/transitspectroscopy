"""The response G calibrated on transits: one G that makes every group give the same depth.

A transit dims the light of every pixel by the same fraction. Before a pixel fills the charge of a
column stays in the column, so the drop of each group's counts (column sum, rows 11-19) depends on the
slope of G at the charges the group passes through. The per-group test (pixel_transit_response.py,
pixel_transit_cut.py) finds groups 3-4 of TRAPPIST-1 o013 giving depths 125 and 292 ppm above groups 1-2
with G fixed to the lamp fit (lamp_G.npz).

Fitted together, for the four TRAPPIST-1 1331 visits:
  - the static misfit of the median ramps (as pixel_phys.py), with each visit's light and first-group
    factor free, so the charges stay those the data record;
  - the transit term: for every column and group with the brightest pixel of the column and its
    neighbours below LG at the end of the group, the measured drop of the counts gained a_gc +- e_gc
    against D_c R_gc, R the model's change per unit dimming and D_c the column's depth (profiled out);
  - G = N + sum a_k H_k (pixel_phys.py basis) with a prior towards the lamp G: SIGG DN up to 50 kDN
    (where the lamps reach), 300 DN above; G stays monotonic.
All other physics (sharing, walls, spill) is held at the values of the starting run.
  python prism_multi/pixel_G_transit.py <new tag> <from tag> <SIGG> <maxiter> <run args of the from tag ...>
Output: runs/prism_multi/pixel/phys_<new tag>.npz (the from run with the new G and the four lights) and
G_transit_<new tag>.txt. Then apply with pixel_phys.py <tag> 0 from<new tag> test<visit> (no glamp).
"""

import glob
import sys
import time
from pathlib import Path

import numpy as np

NEW, FROM, SIGG, MAXIT, RUNARGS = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5:]
OUT = Path('runs/prism_multi/pixel')
LG, D0, WT = 5.5e4, 0.006, 1.
z = np.load(OUT/f'phys_{FROM}.npz')

sys.argv = ['pixel_phys.py', '_G', '0'] + RUNARGS
src = open('prism_multi/pixel_phys.py').read().split('# ---------------------------------------------------------------- fit')[0]
P = {'__name__': 'pp', '__file__': 'prism_multi/pixel_phys.py'}
exec(compile(src, 'prism_multi/pixel_phys.py', 'exec'), P)
jax, jnp, predict, misfit, offset_of = P['jax'], P['jnp'], P['predict'], P['misfit'], P['offset_of']
response, cheb_H, NREF = P['response'], P['cheb_H'], P['NREF']
rows, cols, NR, NC = P['rows'], P['cols'], P['NR'], P['NC']
RSEL = jnp.asarray((rows >= 11) & (rows <= 19))
x, h0, wq = z['x'], np.asarray(z['h']), jnp.asarray(z['wq'])
TRAIN = list(P['TRAIN'])
VIS = {'trappist1a': 'trappist1_1331o001', 'trappist1b': 'trappist1_1331o002',
       'trappist1c': 'trappist1_1331o003', 'trappist1d': 'trappist1_1331o104'}
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def gains_np(A, axis):
    return np.diff(np.concatenate([np.zeros_like(np.take(A, [0], axis)), A], axis), axis=axis)


def shape(T, GA, cols_all):
    """Transit shape (1 at the deepest) from group-1 counts of columns away from the patch."""
    far = ((cols_all < 80) | (cols_all > 140)) & (np.median(GA, 0) > 2e3)
    w = GA[:, far].sum(1)
    w = w/np.median(w)
    sm = np.array([np.median(w[max(i - 4, 0):i + 5]) for i in range(len(w))])
    ok = np.ones(len(w), bool)
    for _ in range(4):
        base = np.polyval(np.polyfit(T[ok] - T.mean(), sm[ok], 2), T - T.mean())
        dip = 1 - sm/base
        ok = dip < 0.1*np.percentile(dip, 99)
    p = np.clip(1 - w/base, 0, None)
    p = np.array([np.median(p[max(i - 2, 0):i + 3]) for i in range(len(p))])
    p[ok] = 0.
    return p/np.percentile(p, 99)


def amp(y, T, p):
    t = (T - T.mean())/np.ptp(T)
    A = np.stack([np.ones_like(t), t, t**2, -p], 1)
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ c
    s = 1.4826*np.median(np.abs(r - np.median(r, 0)), 0)
    return c[3], s*np.sqrt(np.linalg.inv(A.T @ A)[3, 3])


# ---------------------------------------------------------------- measured drops per group and column
TD = {}
for k, name in VIS.items():
    R, T = [], []
    for f in sorted(glob.glob(f'runs/prism_multi/ramps_{name}_*.npz')):
        zz = np.load(f)
        A = zz['ramps'].astype(float)
        for rr, cc in P['C'].HOT:
            if rr in zz['rows'] and cc in zz['cols']:
                i, j = list(zz['rows']).index(rr), list(zz['cols']).index(cc)
                A[:, :, i, j] = 0.5*(A[:, :, i, j - 1] + A[:, :, i, j + 1])
        R.append(A)
        T.append(zz['mid_time'])
    R, T, ca = np.concatenate(R), np.concatenate(T), zz['cols']
    sel = np.asarray(RSEL)
    p = shape(T, gains_np(R[:, :1], 1)[:, 0][:, sel].sum(1), ca)
    jw = np.isin(ca, np.arange(cols[0] - 1, cols[-1] + 2))
    Xw = R[..., jw]
    G = gains_np(Xw[..., 1:-1], 1)[:, :, sel].sum(2)          # (blocks, groups, cols)
    ng = G.shape[1]
    a, e = amp(G.reshape(len(T), -1), T, p)
    pw = np.median(Xw[p == 0], 0).max(1)
    peak3 = np.maximum(np.maximum(pw[:, :-2], pw[:, 1:-1]), pw[:, 2:])
    keep = np.minimum.accumulate(peak3 < LG, axis=0)
    TD[k] = tuple(jnp.asarray(v) for v in (a.reshape(ng, NC), e.reshape(ng, NC), keep.astype(float)))
    log(f'{k}: drops measured in {int(keep.sum())} column-groups (brightest pixel of column and neighbours < '
        f'{LG/1e3:.0f} kDN)')
    del R, Xw


# ---------------------------------------------------------------- objective
def transit_terms(a_, llam, fgi, drops, errs, keep):
    hh = jnp.asarray(h0).at[:5].set(a_)
    lam = jnp.exp(llam.reshape(NR, NC))
    S = predict(lam, wq, hh, fgi, 5)[0]
    S1 = predict(lam*(1 - D0), wq, hh, fgi, 5)[0]
    Rg = jnp.sum(jnp.where(RSEL[None, :, None], P['gains'](S) - P['gains'](S1), 0.), 1)/D0
    w = keep/errs**2
    Dc = jnp.sum(w*drops*Rg, 0)/jnp.sum(w*Rg**2, 0)
    chi = jnp.sum(w*(drops - Dc[None]*Rg)**2)
    return S, chi, Dc, Rg


def visit_loss(a_, llam, fgi, D, sg, drops, errs, keep):
    S, chi, _, _ = transit_terms(a_, llam, fgi, drops, errs, keep)
    S = S + offset_of(D, S, sg, 0.)
    return misfit(D, S, sg) + WT*chi, chi


GRID = jnp.asarray(np.linspace(0., 6.6e4, 34))
GL = response(GRID, jnp.asarray(P['A_LAMP']))                   # the lamp G
SIGv = jnp.where(GRID <= 5e4, SIGG, 300.)


def prior(a_):
    slope = 1 + jax.vmap(jax.grad(lambda q: cheb_H(2*q/NREF - 1) @ a_))(GRID)
    return 0.5*jnp.sum(((response(GRID, a_) - GL)/SIGv)**2) + jnp.sum(jax.nn.softplus((0.3 - slope)/0.02))


VG = jax.jit(jax.value_and_grad(visit_loss, argnums=(0, 1, 2), has_aux=True))
PVG = jax.jit(jax.value_and_grad(prior))
KS = list(VIS)
nl = NR*NC
AL, SCA = np.asarray(P['A_LAMP'], float), 300.  # G coefficients fitted as (a - a_lamp)/300 DN: comparable to the log lights
v0 = np.concatenate([np.zeros(5)] + [x[slice(*P['idx'][k])] for k in KS]
                    + [np.array([z['fg'][TRAIN.index(k)] for k in KS], float)])


def unpack(v):
    return AL + SCA*v[:5], [v[5 + i*nl:5 + (i + 1)*nl] for i in range(len(KS))], v[5 + len(KS)*nl:]


CHI = {}


def f(v):
    a_, ll, fg = unpack(v)
    tot, ga = PVG(jnp.asarray(a_))
    tot, g = float(tot), [np.asarray(ga, float)]
    gl, gf = [], []
    for i, k in enumerate(KS):
        (val, chi), (g1, g2, g3) = VG(jnp.asarray(a_), jnp.asarray(ll[i]), fg[i], P['Dj'][k], P['SGj'][k], *TD[k])
        tot += float(val) + 0.5*fg[i]**2
        CHI[k] = float(chi)
        g[0] = g[0] + np.asarray(g1, float)
        gl.append(np.asarray(g2, float))
        gf.append(float(g3) + fg[i])
    g[0] = g[0]*SCA
    return tot, np.concatenate(g + gl + [np.array(gf)])


def report(v, lab):
    a_, ll, fg = unpack(v)
    tot, _ = f(v)
    st = 0.
    log(f'{lab}: objective {tot:.0f}; transit chi2 per visit ' + ' '.join(f'{k} {CHI[k]:.0f}' for k in KS)
        + f' (of {sum(int(TD[k][2].sum()) for k in KS)} column-groups, {len(KS)*NC} depths)')
    for i, k in enumerate(KS):
        S, chi, Dc, Rg = transit_terms(jnp.asarray(a_), jnp.asarray(ll[i]), fg[i], *TD[k])
        S = S + offset_of(P['Dj'][k], S, P['SGj'][k], 0.)
        st += float(misfit(P['Dj'][k], S, P['SGj'][k]))
        dr, er, kp = (np.asarray(q) for q in TD[k])
        dep = dr/np.asarray(Rg)*1e6
        ref = np.sum((kp*dep/(er/np.asarray(Rg)*1e6)**2)[:2], 0)/np.sum((kp/(er/np.asarray(Rg)*1e6)**2)[:2], 0)
        log(f'  {k}: static misfit {float(misfit(P["Dj"][k], S, P["SGj"][k])):.0f}; per group, depth minus groups 1-2 '
            '(mean over the columns kept, ppm): ' + ' '.join(
                f'{np.mean((dep[g] - ref)[kp[g] > 0]):+.0f}' for g in range(5) if (kp[g] > 0).sum() > 2))
    log(f'  static misfit, four visits: {st:.0f}')
    G = np.asarray(response(GRID, jnp.asarray(a_)) - GL)
    log('  G - lamp G (DN) at 0, 10, ..., 60 kDN: ' + ' '.join(f'{G[i]:+.0f}' for i in range(0, 34, 5))
        + '; slope G\'/lamp G\' - 1 (%) at 5, 15, ..., 55 kDN: ' + ' '.join(
            f'{100*(float(jax.grad(lambda q: response(q, jnp.asarray(a_)))(q0))/float(jax.grad(lambda q: response(q, jnp.asarray(P["A_LAMP"])))(q0)) - 1):+.2f}'
            for q0 in np.arange(5e3, 5.6e4, 1e4)))


t0 = time.time()
log(f'G calibrated on transits from phys_{FROM}; prior to the lamp G {SIGG:.0f} DN up to 50 kDN, 300 above')
report(v0, 'start (lamp G)')
res = __import__('scipy.optimize', fromlist=['minimize']).minimize(
    f, v0, jac=True, method='L-BFGS-B', options=dict(maxiter=MAXIT, maxfun=2*MAXIT))
log(f'fit: {res.nit} iterations ({res.message}); {time.time() - t0:.0f} s')
report(res.x, 'end')
a_, ll, fg = unpack(res.x)
xn = x.copy()
xn[:5] = a_
for i, k in enumerate(KS):
    xn[slice(*P['idx'][k])] = ll[i]
fgn = np.array(z['fg'], float)
for i, k in enumerate(KS):
    fgn[TRAIN.index(k)] = fg[i]
xn[P['IFG'][0]:P['IFG'][1]] = fgn                # pixel_phys.py from<tag> reads the factors from x
hn = h0.copy()
hn[:5] = a_
d = {q: z[q] for q in z.files}
d.update(x=xn, h=hn, fg=fgn, glamp=False)
np.savez(OUT/f'phys_{NEW}.npz', **d)
(OUT/f'G_transit_{NEW}.txt').write_text('\n'.join(lines) + '\n')
