"""Physical model of the PRISM ramps with the incoming flux as the tracked quantity.

Two fluxes: the light that arrives at the detector (incoming, never seen) and the charge that settles
in the pixels (seen). The incoming flux of a visit is a profile across the rows, the same for every
visit (optics), placed at the visit's trace position and scaled by its spectrum:

  phi_v(y, col) = A_v(col) P(y - y0_v(col); col) / int P,      y0_v(col) = polynomial in col (trace<n>)

P is shared by all visits, on a 0.25-pixel grid, smooth along y and across columns. It is constant
through the integration. Pixel i collects Q_i x the incoming flux between its two boundaries (Q_i: flat
field, shared). The boundaries move towards the fuller pixel by the difference of
s(N) = k_y c(N), c = -ln(1 - G(N)/V0) (logarithmic contrast), so the charge that changes hands is the
incoming flux in the strip that moved. No collection loss before a fill. The wall, the passed-on
fraction and its kernel ("hop"), the response G, the capacitance, the offsets and the first-group
factor are those of pixel_phys.py (options hop spillw width relax kxy pwwide logc).

  python prism_multi/pixel_incoming.py selftest                       synthetic checks
  python prism_multi/pixel_incoming.py <tag> <maxiter> from<phys tag> [test<visit>] [trace<n>]
       [fromin<incoming tag>] [gfix<lamp tag>] [gprior<lamp tag>]     (from validation/; from<phys tag>: walls, shared physics and the
       light used to start the profile; fromin: start from an earlier incoming run; maxiter 0 with
       fromin: only the held-out visit is fitted)
  gfix<t>    per-pixel response G_i = G + d2 (N/20 kDN)^2 + d3 (N/20 kDN)^3, d fixed to the lamp
             measurement lamp_gpix_<t>.npz (lamp_gpix.py)
  gprior<t>  the same d free per pixel, with the lamp measurement and its covariance as the prior
Writes runs/prism_multi/pixel/in_<tag>.npz and .log.
"""

import sys
import time
from pathlib import Path

import numpy as np

ARGS = sys.argv[1:]
SELFTEST = ARGS[:1] == ['selftest']
IN_TAG, IN_MAXIT = ('selftest', 0) if SELFTEST else (ARGS[0], int(ARGS[1]))
IN_FROM = ([a[4:] for a in ARGS if a.startswith('from') and not a.startswith('fromin')] or ['L1'])[0]
IN_FROMIN = ([a[6:] for a in ARGS if a.startswith('fromin')] or [None])[0]
TEST = ([a[4:] for a in ARGS if a.startswith('test')] or ['wasp39'])[0]
TDEG = int(([a[5:] for a in ARGS if a.startswith('trace')] or ['1'])[0])
GFIX = ([a[4:] for a in ARGS if a.startswith('gfix')] or [None])[0]
GPRIOR = ([a[6:] for a in ARGS if a.startswith('gprior')] or [None])[0]
GSC = 2e4                                                 # charge scale of the per-pixel curvature terms

# the physical model: data, response, readout, offsets, misfit, wall parameters (pixel_phys.py)
sys.argv = ['pixel_phys.py', f'_in_{IN_TAG}', '0', 'hop', 'spillw', 'width', 'relax', 'kxy', 'pwwide', 'logc',
            f'test{TEST}']
_src = open('prism_multi/pixel_phys.py').read().split('# ---------------------------------------------------------------- fit')[0]
exec(compile(_src, 'prism_multi/pixel_phys.py', 'exec'))
Path(OUT/f'phys__in_{IN_TAG}.log').unlink(missing_ok=True)

LOGF = OUT/f'in_{IN_TAG}.log'
LOGF.write_text('')


def log(s):
    print(s, flush=True)
    with open(LOGF, 'a') as f:
        f.write(s + '\n')


DY = 0.05
YLO, YHI = float(rows[0]) - 0.5, float(rows[-1]) + 0.5
YF = np.arange(YLO, YHI + 1e-9, DY)                      # fine grid for the incoming flux
UK = np.arange(-8., 10.5 + 1e-9, 0.25)                    # profile knots, offset from the trace
NU = len(UK)
XC = (np.asarray(cols, float) - cols.mean())/(np.ptp(cols)/2)   # columns scaled to -1..1
YFj, UKj, XCj = jnp.asarray(YF), jnp.asarray(UK), jnp.asarray(XC)
EDGEj = jnp.asarray(np.asarray(rows[:-1], float) + 0.5)
SIG_U, SIG_X, SIG_Q, SIG_C = 0.25, 0.05, 0.03, 0.01       # priors: smooth in y, smooth across columns,
                                                          # flat field, profile centroid (pixels)


def trace(tc):
    """Trace centre per column: polynomial of degree TDEG in the scaled column."""
    return sum(tc[k]*XCj**k for k in range(TDEG + 1))


def cumflux(logP, A, y0):
    """Cumulative incoming flux along y per column, (len(YF), columns), total A per column."""
    P = jnp.exp(logP)                                     # (columns, knots)
    u = YFj[:, None] - y0[None, :]
    phi = jax.vmap(lambda uc, Pc: jnp.interp(uc, UKj, Pc), in_axes=(1, 0), out_axes=1)(u, P)
    cum = jnp.concatenate([jnp.zeros((1, phi.shape[1])), jnp.cumsum(0.5*(phi[1:] + phi[:-1])*DY, 0)])
    return cum/cum[-1:]*A[None]


def collect(cum, yb):
    """Incoming flux between consecutive boundaries yb (rows + 1, columns)."""
    at = jax.vmap(lambda yc, cc: jnp.interp(yc, YFj, cc), in_axes=(1, 1), out_axes=1)(yb, cum)
    return at[1:] - at[:-1]


def response_pix(N, a, gd):
    """Shared response plus the pixel's own curvature (zero value and slope at N = 0)."""
    if isinstance(gd, float):
        return response(N, a)
    return response(N, a) + gd[..., 0]*(N/GSC)**2 + gd[..., 1]*(N/GSC)**3


def readout_in(N, Nsat, a, gd):
    """readout() of pixel_phys.py with the per-pixel response."""
    X = response_pix(N, a, gd)
    m = jax.nn.sigmoid((Nsat - N)/DW - 3.)
    Pd = jnp.pad(X, ((0, 0), (1, 1), (1, 1)), mode='edge')
    cap = AV*(Pd[:, :-2, 1:-1] + Pd[:, 2:, 1:-1] - 2*X) + AH*(Pd[:, 1:-1, :-2] + Pd[:, 1:-1, 2:] - 2*X)
    return X + m*cap


def boundaries(N, p, gd=0.):
    s = p['ky']*(-jnp.log1p(-jnp.clip(response_pix(N, p['a'], gd)/p['V0'], 0., 0.999)))
    d = 0.5*jnp.tanh((s[1:] - s[:-1])/0.5)                 # towards the fuller pixel, at most half a pixel
    inner = EDGEj[:, None] + d
    return jnp.concatenate([jnp.full((1, N.shape[1]), YLO), inner, jnp.full((1, N.shape[1]), YHI)])


def evolve_in(cum, Q, Nsat, p, ng, dt0=1., gd=0.):
    """Retained charge at the end of every group and the charge lost, from the incoming flux."""
    Ws = kernel(p['lxs'], p['lys'])
    Wsum = sum(Ws)

    def step(carry, dt):
        N, Cx, lost = carry
        J = Q*collect(cum, boundaries(N, p, gd))
        N = N + J*dt
        rho = jnp.clip(p['rho0'] + p['A2']*(1 - jnp.exp(-Cx/p['L2'])), 0., 1.)
        for _ in range(NCAS):
            E = DW*jax.nn.softplus((N - Nsat)/DW)
            N, Cx = N - E, Cx + E
            Rr = rho*E
            got = 0.
            for w, (dy, dx) in zip(Ws, OFFS):
                N = N + sh(Rr*w/Wsum, -dy, -dx, 'constant')
                got = got + Rr*w/Wsum
            lost = lost + jnp.sum(E - got)
        E = DW*jax.nn.softplus((N - Nsat)/DW)
        N, lost = N - E, lost + jnp.sum(E)
        return (N, Cx + E, lost), (N, lost)

    dts = (jnp.ones(ng*NSUB)/NSUB).at[:NSUB].mul(dt0)
    Z = jnp.zeros((NR, NC))
    _, (Ns, ls) = jax.lax.scan(jax.checkpoint(step), (Z, Z, 0.), dts)
    return Ns[NSUB - 1::NSUB], ls[NSUB - 1::NSUB]


def predict_in(logP, Q, A, y0, wq, h, fg, ng, gd=0.):
    p = params(h)
    Nsat = W0 + 1e3*wq
    N, lost = evolve_in(cumflux(logP, A, y0), Q, Nsat, p, ng, 1 + 0.01*fg, gd)
    return readout_in(N, Nsat, p['a'], gd), N, lost


# ---------------------------------------------------------------- synthetic checks
def selftest():
    h = jnp.asarray(np.load(OUT/f'phys_{IN_FROM}.npz')['h'])
    p = params(h)
    ok = []

    def rep(name, cond, msg):
        ok.append(bool(cond))
        print(f'{"PASS" if cond else "FAIL"} {name}: {msg}')

    flat = jnp.zeros((NC, NU))
    Q1 = jnp.ones((NR, NC))
    big = jnp.full((NR, NC), 1e9)
    ng = 5
    # A: uniform incoming flux -> no boundary moves, every pixel the same, linear in time
    A = jnp.full(NC, 1e3*NR)
    N, _ = evolve_in(cumflux(flat, A, jnp.full(NC, 15.)), Q1, big, p, ng)
    lin = np.arange(1, ng + 1)[:, None, None]*1e3
    rep('A uniform', np.abs(np.asarray(N) - lin).max() < 1e-6*lin.max(),
        f'max |N - 1000 t| = {np.abs(np.asarray(N) - lin).max():.2e} DN')
    # B: a bright trace, no wall: charge conserved and the core gives light to its neighbours
    logP = jnp.asarray(np.tile(-0.5*((UK/0.45)**2), (NC, 1)) + np.log(np.exp(-np.abs(UK)/1.8)*0.05
                       + np.exp(-0.5*(UK/0.45)**2))[None]*0)
    logP = jnp.asarray(np.log(np.exp(-0.5*(UK/0.45)**2) + 0.05*np.exp(-np.abs(UK)/1.8)))[None].repeat(NC, 0)
    A = jnp.full(NC, 4e4)
    y0 = jnp.full(NC, 14.9)
    cum = cumflux(logP, A, y0)
    N0, _ = evolve_in(cum, Q1, big, dict(p, ky=0.), ng)
    N1, _ = evolve_in(cum, Q1, big, p, ng)
    tot = float(np.asarray(N1)[-1].sum())
    rep('B conservation', abs(tot - 5*float(A.sum())) < 1e-6*tot, f'sum of charge {tot:.6e}, light {5*float(A.sum()):.6e}')
    i15, i14 = list(rows).index(15), list(rows).index(14)
    d15 = float(np.asarray(N1 - N0)[-1, i15].mean())
    d14 = float(np.asarray(N1 - N0)[-1, i14].mean())
    rep('B direction', d15 < 0 < d14, f'core {d15:+.0f} DN, row 14 {d14:+.0f} DN after 5 groups (sharing on minus off)')
    # C: the same with the wall: charge conserved up to what is lost or leaves the patch
    Nsat = jnp.full((NR, NC), float(W0))
    N2, lost = evolve_in(cum, Q1, Nsat, p, 8)
    rep('C wall', float(np.asarray(N2).max()) <= float(W0) + 1, f'max charge {float(np.asarray(N2).max()):.0f} (wall {float(W0):.0f}); '
        f'lost {float(lost[-1])/(8*float(A.sum())):.4f} of the light')
    # D: gradient against finite differences (shared and per-visit numbers)
    D_ = jnp.asarray(np.asarray(readout(N1, big, p['a'])))
    sg = jnp.full(D_.shape, 10.)

    def f(v):
        lp = logP.at[3, 30].add(v[0])
        S, _, _ = predict_in(lp, Q1, A*jnp.exp(v[1]), y0 + v[2], jnp.zeros((NR, NC)), h.at[6].add(v[3]), 0., ng)
        return misfit(D_ + 50., S, sg)
    v0 = jnp.asarray([0.1, 0.01, 0.0123, 0.05])   # trace off the knot grid (interpolation kinks)
    gr = np.asarray(jax.grad(f)(v0))
    fd = [(float(f(v0.at[k].add(1e-5))) - float(f(v0.at[k].add(-1e-5))))/2e-5 for k in range(4)]
    rep('D gradient', np.allclose(gr, fd, rtol=1e-4, atol=1e-6), 'grad ' + ' '.join(f'{g_:+.4e}' for g_ in gr)
        + ' | fd ' + ' '.join(f'{g_:+.4e}' for g_ in fd))
    print('all passed' if all(ok) else 'SOME FAILED')


if SELFTEST:
    selftest()
    sys.exit()

# ---------------------------------------------------------------- parameters
# shared: h (NH), walls (NR NC), flat field (NR NC, log), profile (NC NU, log); per visit: log A (NC),
# trace (TDEG + 1); first-group factor per visit
NT = TDEG + 1
off = NH
I_WQ = (off, off + NR*NC); off += NR*NC
I_QF = (off, off + NR*NC); off += NR*NC
I_LP = (off, off + NC*NU); off += NC*NU
NSH = off
IV = {}
for k in TRAIN:
    IV[k] = (off, off + NC + NT)
    off += NC + NT
I_FG = (off, off + len(TRAIN)); off += len(TRAIN)
NGD = NR*NC*2 if GPRIOR else 0
I_GD = (off, off + NGD); off += NGD                       # per-pixel curvature (gprior only), last
n_in = off
GL = np.load(OUT/f'lamp_gpix_{GFIX or GPRIOR}.npz') if (GFIX or GPRIOR) else None
GD_MU = jnp.asarray(GL['mean']) if GL is not None else None
GD_ICV = jnp.asarray(np.linalg.inv(GL['cov'])) if GL is not None else None


def gd_of(x):
    """Per-pixel curvature in use: fixed (gfix), free (gprior) or none."""
    if GPRIOR:
        return jnp.asarray(x[I_GD[0]:I_GD[1]]).reshape(NR, NC, 2)
    return GD_MU if GFIX else 0.


def unpack_shared(x):
    return (x[:NH], x[I_WQ[0]:I_WQ[1]].reshape(NR, NC), jnp.exp(x[I_QF[0]:I_QF[1]]).reshape(NR, NC),
            x[I_LP[0]:I_LP[1]].reshape(NC, NU))


def priors_in(h, wq, qf, logP, fg):
    d2u = logP[:, 2:] - 2*logP[:, 1:-1] + logP[:, :-2]
    d1x = logP[1:] - logP[:-1]
    P = jnp.exp(logP)
    cen = (P @ UKj)/P.sum(1)                              # anchors the profile against the trace
    return (priors(h, wq, fg) + 0.5*jnp.sum((qf/SIG_Q)**2) + 0.5*jnp.sum((d2u/SIG_U)**2)
            + 0.5*jnp.sum((d1x/SIG_X)**2) + 0.5*jnp.sum((cen/SIG_C)**2))


def visit_loss_in(h, wq, qf, logP, la, tc, fgi, gd, D, sg, ng):
    S, _, _ = predict_in(logP, jnp.exp(qf), jnp.exp(la), trace(tc), wq, h, fgi, ng, gd)
    S = S + fit_offset(D, S, sg)
    return misfit(D, S, sg)


VG_IN = jax.jit(jax.value_and_grad(visit_loss_in, argnums=(0, 1, 2, 3, 4, 5, 6, 7)), static_argnums=(10,))
PRI_IN = jax.jit(jax.value_and_grad(priors_in, argnums=(0, 1, 2, 3, 4)))


def loss_grad_in(x):
    x = jnp.asarray(x)
    h, wq = x[:NH], x[I_WQ[0]:I_WQ[1]].reshape(NR, NC)
    qf, logP = x[I_QF[0]:I_QF[1]].reshape(NR, NC), x[I_LP[0]:I_LP[1]].reshape(NC, NU)
    fg = x[I_FG[0]:I_FG[1]]
    tot, gs = PRI_IN(h, wq, qf, logP, fg)
    g = np.zeros(n_in)
    acc = [np.array(v, float) for v in gs]                # h, wq, qf, logP, fg
    gd = gd_of(x) if (GFIX or GPRIOR) else jnp.zeros((NR, NC, 2))
    ggd = np.zeros((NR, NC, 2))
    if GPRIOR:                                            # lamp prior on the per-pixel curvature
        dv = np.asarray(gd) - np.asarray(GD_MU)
        Wd = np.einsum('rcij,rcj->rci', np.asarray(GD_ICV), dv)
        tot = tot + 0.5*float(np.sum(dv*Wd))
        ggd += Wd
    for i, k in enumerate(TRAIN):
        v = x[slice(*IV[k])]
        val, (gh, gw, gq, gl, ga, gt, gf, gg) = VG_IN(h, wq, qf, logP, v[:NC], v[NC:], fg[i], gd, Dj[k], SGj[k],
                                                      Dj[k].shape[0])
        ggd += np.asarray(gg)
        tot = tot + val
        acc[0] += np.asarray(gh)
        acc[1] += np.asarray(gw)
        acc[2] += np.asarray(gq)
        acc[3] += np.asarray(gl)
        acc[4][i] += float(gf)
        g[slice(*IV[k])] = np.r_[np.asarray(ga), np.asarray(gt)]
    g[:NH], g[I_WQ[0]:I_WQ[1]], g[I_QF[0]:I_QF[1]] = acc[0], acc[1].ravel(), acc[2].ravel()
    g[I_LP[0]:I_LP[1]], g[I_FG[0]:I_FG[1]] = acc[3].ravel(), acc[4]
    if GPRIOR:
        g[I_GD[0]:I_GD[1]] = ggd.ravel()
    return float(tot), g


def trace_from_light(lam):
    """Trace centre per column from a light map (centroid within 3 rows of the peak), fitted polynomial."""
    r = np.asarray(rows, float)
    c = []
    for j in range(NC):
        k = int(np.argmax(lam[:, j]))
        s_ = slice(max(k - 3, 0), k + 4)
        c.append(np.sum(r[s_]*lam[s_, j])/np.sum(lam[s_, j]))
    return np.polynomial.polynomial.polyfit(XC, np.array(c), TDEG)


# ---------------------------------------------------------------- start
t0 = time.time()
log(f'incoming flux model: shared profile ({NU} knots of 0.25 pixel per column), trace of degree {TDEG}, '
    f'flat field, logarithmic contrast; {n_in} numbers, {NSH} shared; {len(TRAIN)} training visits')
x0 = np.zeros(n_in)
zp = np.load(OUT/f'phys_{IN_FROM}.npz')
xp = zp['x']
x0[:NH] = xp[:NH]
x0[I_WQ[0]:I_WQ[1]] = xp[NH:NH + NR*NC]
x0[I_FG[0]:I_FG[1]] = xp[IFG[0]:IFG[1]]
LAM = {k: np.exp(xp[slice(*idx[k])]).reshape(NR, NC) for k in TRAIN}
samples = [[] for _ in range(NC)]
for k in TRAIN:
    tc = trace_from_light(LAM[k])
    y0 = np.polynomial.polynomial.polyval(XC, tc)
    x0[IV[k][0]:IV[k][0] + NC] = np.log(LAM[k].sum(0))
    x0[IV[k][0] + NC:IV[k][1]] = tc
    for j in range(NC):
        samples[j] += list(zip(np.asarray(rows, float) - y0[j], LAM[k][:, j]/LAM[k][:, j].sum()))
lp0 = np.zeros((NC, NU))
for j in range(NC):
    u_, v_ = np.array(samples[j]).T
    o = np.argsort(u_)
    lp0[j] = np.log(np.maximum(np.interp(UK, u_[o], v_[o]), 1e-5))
lp0 -= np.log((np.exp(lp0) @ np.ones(NU))[:, None]*0.25)
x0[I_LP[0]:I_LP[1]] = lp0.ravel()
log(f'start from phys_{IN_FROM}: trace centres (median over visits, column {int(cols[0])}..{int(cols[-1])}) '
    + ' '.join(f'{k} {np.polynomial.polynomial.polyval(XC[[0, -1]], x0[IV[k][0] + NC:IV[k][1]])[0]:.2f}/'
               f'{np.polynomial.polynomial.polyval(XC[[0, -1]], x0[IV[k][0] + NC:IV[k][1]])[1]:.2f}' for k in TRAIN))
if IN_FROMIN:
    xs = np.load(OUT/f'in_{IN_FROMIN}.npz')['x']
    if len(xs) < n_in:                                    # adding the per-pixel curvature: start at the lamp
        x0[:len(xs)] = xs
        x0[I_GD[0]:I_GD[1]] = np.asarray(GD_MU).ravel()
    else:
        x0 = xs.copy()
    log(f'starting from in_{IN_FROMIN}')
x = x0
if IN_MAXIT > 0:
    log(f'start loss {loss_grad_in(x0)[0]:.0f}')
    res = run(None, x0, IN_MAXIT, vg=loss_grad_in)
    x = res.x
    log(f'fit: loss {res.fun:.0f} after {res.nit} iterations ({res.message}); {time.time() - t0:.0f} s')
    np.savez(OUT/f'in_{IN_TAG}.npz', x=x, partial=True)
    jax.clear_caches()
h, wq, Qf, logP = unpack_shared(jnp.asarray(x))
p = {k_: v for k_, v in params(h).items()}
log(f'boundary law: k_y {float(p["ky"]):.4f}, V0 {float(p["V0"])/1e3:.2f} kDN; passed on {float(p["rho0"]):.4f} '
    f'{float(p["A2"]):+.4f} (1 - exp(-C/{float(p["L2"]):.0f} DN))')
log(f'flat field: spread {np.std(np.asarray(Qf)):.4f}; profile: width (rms within 1.5 px) median '
    f'{np.median([np.sqrt(np.sum(np.exp(lp)[np.abs(UK) < 1.5]*UK[np.abs(UK) < 1.5]**2)/np.sum(np.exp(lp)[np.abs(UK) < 1.5])) for lp in np.asarray(logP)]):.3f} px')

# ---------------------------------------------------------------- held-out visit
RT = REC[TEST]
ngT = RT.shape[0]
MT = (RT[-1] - RT[-2] < 0.02*RT[0]) & (RT[-1] > 5.2e4)
MTj, wqj, DT, SGT = jnp.asarray(MT), jnp.asarray(wq), Dj[TEST], SGj[TEST]
GDX = gd_of(np.asarray(x)) if (GFIX or GPRIOR) else 0.
if GFIX or GPRIOR:
    gdn = np.asarray(GDX)
    lmn = np.asarray(GD_MU)
    hs = np.asarray(GL['has'])
    log(f'per-pixel curvature ({"fixed to the lamp" if GFIX else "free, lamp prior"}): departure at 20 kDN '
        f'(d2 + d3) spread {np.std(gdn.sum(-1)[hs]):.1f} DN over lit pixels; against the lamp: '
        f'r {np.corrcoef(gdn.sum(-1)[hs], lmn.sum(-1)[hs])[0, 1]:+.2f}, rms difference '
        f'{np.sqrt(np.mean((gdn - lmn).sum(-1)[hs]**2)):.1f} DN')


def loss_test_in(v):
    wt = jnp.where(MTj, v[NC + NT:NC + NT + NR*NC].reshape(NR, NC), wqj)
    S, _, _ = predict_in(logP, Qf, jnp.exp(v[:NC]), trace(v[NC:NC + NT]), wt, h, v[-1], ngT, GDX)
    S = S + fit_offset(DT, S, SGT)
    return misfit(DT, S, SGT) + 0.5*v[-1]**2


lam0 = np.asarray(LAMP(RT[0]))
v0 = np.r_[np.log(lam0.sum(0)), trace_from_light(lam0), np.asarray(wq).ravel(), 0.]
rl = run(loss_test_in, v0, 3000)
vT = rl.x
wqT = np.where(MT, vT[NC + NT:NC + NT + NR*NC].reshape(NR, NC), np.asarray(wq))
AT, tcT = np.exp(vT[:NC]), vT[NC:NC + NT]
ST, NT_, lostT = predict_in(logP, Qf, jnp.asarray(AT), trace(jnp.asarray(tcT)), jnp.asarray(wqT), h, vT[-1], ngT, GDX)
ST = np.asarray(ST)
offT = np.asarray(fit_offset(DT, jnp.asarray(ST), SGT))
ST = ST + offT
cumT = cumflux(logP, jnp.asarray(AT), trace(jnp.asarray(tcT)))
restT = np.asarray(Qf*collect(cumT, jnp.concatenate([jnp.full((1, NC), YLO), EDGEj[:, None]*jnp.ones((1, NC)),
                                                      jnp.full((1, NC), YHI)])))
log(f'held-out {TEST}: spectrum, trace, walls of the {int(MT.sum())} pixels with a plateau and the first group fitted '
    f'({rl.nit} iterations); first group {1 + 0.01*vT[-1]:.4f}; trace {np.polynomial.polynomial.polyval(XC[[0, -1]], tcT)[0]:.3f}'
    f' .. {np.polynomial.polynomial.polyval(XC[[0, -1]], tcT)[1]:.3f}')
log('  median |miss| of the counts gained per group (DN), and in units of the noise:')
mg = np.abs(gains(ST, np) - gains(RT, np))
SG_ = np.asarray(SGT)
for lab, sel in class_masks(RT):
    if sel.any():
        log(f'    {lab:28s}: {np.median(mg[sel]):6.0f} DN, {np.median((mg/SG_)[sel]):6.1f} sigma')
GD, GM = gains(RT, np), gains(ST, np)
log('  counts gained in each group, model - data (DN), median over columns; in brackets the data (kDN)')
for r in range(12, 19):
    i = list(rows).index(r)
    log(f'    row {r}: ' + ' '.join(f'{v:+6.0f}' for v in np.median(GM[:, i] - GD[:, i], 1)) + '   ('
        + ' '.join(f'{v/1e3:.2f}' for v in np.median(GD[:, i], 1)) + ')')
i15 = list(rows).index(15)
d15 = ST[:, i15] - RT[:, i15]
log('  row 15, model - data, 16-84% over columns, groups 1-3: ' + ' '.join(
    f'[{np.percentile(d15[g], 16):+.0f},{np.percentile(d15[g], 84):+.0f}]' for g in range(3)))
np.savez(OUT/f'in_{IN_TAG}.npz', x=x, h=np.asarray(h), wq=np.asarray(wq), flat=np.asarray(Qf), logP=np.asarray(logP),
         uk=UK, rows=rows, cols=cols, train=TRAIN, test=TEST, test_model=ST, test_recorded=RT, test_light=restT,
         test_wq=wqT, test_off=offT, test_spectrum=AT, test_trace=tcT, test_charge=np.asarray(NT_), logc=True, gd=np.asarray(GDX) if (GFIX or GPRIOR) else 0., gmode=('fix' if GFIX else 'prior' if GPRIOR else 'none'),
         kxy=True, pwwide=True, famoff=False)
log(f'done in {time.time() - t0:.0f} s')
