"""Plain plots of the delta-sharing fit with lost charge (delta_wfl): observed against linear counts per dataset for
the brightest pixel and its neighbours, and maps of counts, onsets and the count where a pixel departs from linear
by 1%, measured per pixel from its own lamp ramps. Run from validation/.
Output: prism_multi/doc/pixel/linear_vs_observed.pdf, maps.png, numbers in runs/prism_multi/pixel/plots.txt.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import jax

jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_colsum_lc as C  # noqa: E402

OUT = Path('runs/prism_multi/pixel')
DOC = Path('prism_multi/doc/pixel')
DOC.mkdir(parents=True, exist_ok=True)
TAG = sys.argv[1] if len(sys.argv) > 1 else 'wfl'
WALL = TAG.startswith('wall_')
z = np.load(OUT/(f'{TAG}.npz' if WALL else f'delta_{TAG}.npz'))
SUF = '_' + TAG if WALL else ''
rows, cols, Q_p, c_, h_, tau = z['rows'], z['cols'], z['q'], z['c'], z['h'], float(z['tau'])
x_ = z['x']
NH = len(z['h'])
NR, NC = len(rows), len(cols)
SC, SIG, DW, RK, PAD, XLAMP = 6e4, 3., 100., 2, 4, 2e4
C0, C1 = 90, 126
BLUE, ORANGE, TEAL, INK2, GRID, SURFACE = '#2a78d6', '#d9711c', '#2e9e8f', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE, 'font.size': 10,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID,
                     'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'axes.titlesize': 10, 'axes.titlelocation': 'left'})
lines = []


def log(s):
    lines.append(s)
    print(s, flush=True)


# shared curve below 20 kDN, as in pixel_delta.py
d_ = np.load('runs/prism_multi/brainstorm/lamp_meds.npz')
EP = ('2024', '2025', '2026')
mL = np.mean([d_[k] for k in EP], axis=0).astype(float)


def lamp_arrays(m):
    rate0 = (m[10] - m[0])/10
    return m - m[0] + rate0, rate0


XL, rate0 = lamp_arrays(mL)
tL = np.arange(mL.shape[0], dtype=float)
AA, BB = np.zeros((3, 3)), np.zeros(3)
for r_ in range(10, 21):
    for c0_ in range(16, 336):
        g = np.nonzero((XL[:, r_, c0_] < XLAMP) & (tL >= 3))[0]
        if len(g) < 25 or rate0[r_, c0_] < 40:
            continue
        x1 = XL[g, r_, c0_]
        u_ = x1/SC
        D_ = np.stack([x1*u_**(n + 1) for n in range(3)], 1)
        P_ = np.c_[np.ones(len(g)), tL[g]]
        Pr = lambda v: v - P_ @ np.linalg.lstsq(P_, v, rcond=None)[0]
        Dp, yp = Pr(D_), Pr(x1)
        AA += Dp.T @ Dp
        BB += -Dp.T @ yp
ELOW = np.linalg.solve(AA, BB)
U0 = XLAMP/SC


def Tn(n, x):
    return np.ones_like(x) if n == 0 else (x if n == 1 else 2*x*x - 1)


def lin_np(X):
    u = X/SC
    v = np.maximum(u - U0, 0.)/(1 - U0)
    return X + X*sum(ELOW[n]*u**(n + 1) for n in range(3)) + X*v**2*sum(c_[n]*Tn(n, 2*v - 1) for n in range(3))


grid = np.linspace(0, 7.5e4, 7501)
Lg = lin_np(grid)
mono = np.maximum.accumulate(Lg)


def recorded(S):
    """Curve inverted: what the detector records for linearised charge S."""
    return np.interp(S, mono, grid)


OFF = [(dr, dc) for dr in range(-RK, RK + 1) for dc in range(-RK, RK + 1) if (dr, dc) != (0, 0)]
OR = jnp.array([o[0] for o in OFF], float)
OC = jnp.array([o[1] for o in OFF], float)
OK_ = np.ones((len(OFF), NR, NC), bool)
for n_o, (dr, dc) in enumerate(OFF):
    v_ = np.zeros((NR, NC), bool)
    v_[max(0, -dr):NR - max(0, dr), max(0, -dc):NC - max(0, dc)] = True
    OK_[n_o] = v_
OK_ = jnp.asarray(OK_)
ODR, ODC = jnp.array([o[0] for o in OFF]), jnp.array([o[1] for o in OFF])
hj = jnp.asarray(h_)
qj = jnp.asarray(Q_p)


def kernel(h):
    Au, Ad, Al, Ar, l_ = jnp.exp(h[:5])
    r2 = OR**2 + OC**2
    cos2, sin2 = OR**2/r2, OC**2/r2
    if 'lud' in z.files and bool(z['lud']):
        l_ = jnp.where(OR > 0, l_, jnp.exp(h[9]))*cos2 + jnp.exp(h[10])*sin2
    return (jnp.where(OR > 0, Au, Ad)*cos2 + jnp.where(OC > 0, Ar, Al)*sin2)*jnp.exp(-(jnp.sqrt(r2) - 1)/l_)


NIT_ = int(z['nit']) if 'nit' in z.files else 0
SCALE = jnp.asarray(z['scale']) if 'scale' in z.files else (jnp.exp(jnp.asarray(z['sp'])) if 'sp' in z.files else 1.)
DAMP_ = float(z['damp']) if 'damp' in z.files else 0.5
DPOW_ = len(z['h']) > 8 and float(z['h'][8]) != 0.


def model_t(lam, t):
    Q = lam[None]*t[:, None, None]
    K = kernel(hj)
    gw = jnp.exp(hj[6])
    keep = jax.nn.sigmoid(hj[5])

    def share(X, gate_, keep_g):
        def step(S, o):
            k_, dr, dc, ok_ = o
            dQ = DW*jax.nn.softplus((X - jnp.roll(X, (-dr, -dc), axis=(1, 2)))/DW)
            F = SCALE*k_*gate_*dQ*ok_*(jnp.exp(hj[8]*jnp.log(jnp.maximum(dQ, 1.)/2e4)) if DPOW_ else 1.)
            return S - F + keep_g*jnp.roll(F, (dr, dc), axis=(1, 2)), None
        return jax.lax.scan(step, Q, (K, ODR, ODC, OK_))[0]

    if not WALL:
        return share(Q, jax.nn.sigmoid((Q - qj)/gw), keep), Q
    Wl = float(z['WBASE']) + 2e3*hj[7] + 1e3*jnp.asarray(z['wq'])
    Kn = K/K.sum()

    def wall(S):
        def wall_pass(S, _):
            E = 100.*jax.nn.softplus((S - Wl)/100.)

            def move(acc, o):
                k_, dr, dc, ok_ = o
                return acc + jnp.roll(k_*E*ok_, (dr, dc), axis=(1, 2)), None

            arrive = jax.lax.scan(move, jnp.zeros_like(S), (Kn, ODR, ODC, OK_))[0]
            return S - E + keep*arrive, None
        return jax.lax.scan(wall_pass, S, None, length=4)[0]

    S = wall(share(Q, jax.nn.sigmoid((Q - qj)/gw), 1.))
    for _ in range(NIT_):
        new = wall(share(S, jax.nn.sigmoid((S - qj)/gw), 1.))
        S = (1 - DAMP_)*S + DAMP_*new
    return S, Q


MEANS = ('wasp39', 'trappist1a', 'trappist1b', 'trappist1c', 'trappist1d')
TRAIN = ['trappist1a', 'trappist1b', 'trappist1c', 'trappist1d', 'hats72', 'toi3714', 'toi3984', 'kepler51', 'lp791', 'ph2a', 'wasp6', 'wasp19a']


def load(k):
    ramps, times, first, r_, c__, b_ = C.load_blocks(C.VISITS[k], 'runs/prism_multi/means' if k in MEANS else 'runs/prism_multi')
    keep = first >= 1000
    ci = np.searchsorted(c__, cols)
    if k == 'wasp39':
        T0 = json.load(open('runs/wasp39/juliet/white_prism.json'))['t0'] - 2400000.5
        m = np.median(ramps[keep][np.abs(times[keep] - T0) > 0.09][:, :, :, ci], axis=0)
    else:
        m = np.median(ramps[keep][:200][:, :, :, ci], axis=0)
    for rr, cc in C.HOT:
        if rr in rows and cc in cols:
            i, j = list(rows).index(rr), list(cols).index(cc)
            m[:, i, j] = 0.5*(m[:, i, j - 1] + m[:, i, j + 1])
    return m


V = {k: load(k) for k in TRAIN + ['wasp39']}
off = 3 + NH + 1 + NR*NC + (NR*NC if WALL else 0) + (NR*NC if 'sp' in z.files else 0)
SAVED = [str(v) for v in z['train']] if 'train' in z.files else TRAIN
LAM = {}
for k in SAVED:
    if k in TRAIN:
        LAM[k] = np.exp(x_[off:off + NR*NC].reshape(NR, NC))
    off += NR*NC
HELD = [k for k in TRAIN if k not in LAM]           # visits the fit did not see: their light is fitted below
inside = np.zeros((NR, NC), bool)
inside[:, PAD:-PAD] = True
ins = jnp.asarray(inside)
# held-out WASP-39: only its light
LXo = jnp.asarray(lin_np(V['wasp39']))
tg5 = jnp.arange(1., 6.).at[0].add(tau)
fo = jax.jit(jax.value_and_grad(lambda l: jnp.sum((jnp.sqrt(1 + ((LXo - model_t(jnp.exp(l), tg5)[0])/SIG)**2) - 1)*ins[None])))
rl = minimize(lambda v: tuple(np.asarray(a, float).ravel() if a.ndim else float(a) for a in fo(jnp.asarray(v.reshape(NR, NC)))),
              np.log(np.maximum(V['wasp39'][0], 5.)).ravel(), jac=True, method='L-BFGS-B', options=dict(maxiter=4000))
LAM['wasp39'] = np.exp(rl.x.reshape(NR, NC))
log(f'WASP-39 light fit: loss per value {rl.fun/(5*float(ins.sum())):.1f}, {rl.nit} iterations')
for k in HELD:
    LXk = jnp.asarray(lin_np(V[k]))
    tgk = jnp.arange(1., V[k].shape[0] + 1.).at[0].add(tau)
    fk = jax.jit(jax.value_and_grad(lambda l: jnp.sum((jnp.sqrt(1 + ((LXk - model_t(jnp.exp(l), tgk)[0])/SIG)**2) - 1)*ins[None])))
    rk = minimize(lambda v: tuple(np.asarray(a, float).ravel() if a.ndim else float(a) for a in fk(jnp.asarray(v.reshape(NR, NC)))),
                  np.log(np.maximum(V[k][0], 5.)).ravel(), jac=True, method='L-BFGS-B', options=dict(maxiter=4000))
    LAM[k] = np.exp(rk.x.reshape(NR, NC))
    log(f'held-out {k} light fit: loss per value {rk.fun/(V[k].shape[0]*float(ins.sum())):.1f}, {rk.nit} iterations')
# 1. observed against linear, one page per dataset
NICE = {'trappist1a': 'TRAPPIST-1 visit 1', 'trappist1b': 'TRAPPIST-1 visit 2', 'trappist1c': 'TRAPPIST-1 visit 3', 'trappist1d': 'TRAPPIST-1 visit 4', 'hats72': 'HATS-72',
        'toi3714': 'TOI-3714', 'toi3984': 'TOI-3984', 'kepler51': 'Kepler-51', 'lp791': 'LP 791-18', 'ph2a': 'PH2', 'wasp6': 'WASP-6', 'wasp19a': 'WASP-19', 'wasp39': 'WASP-39 (held out)'}
fitm = (cols >= C0) & (cols < C1)
misses = {}
with PdfPages(DOC/f'linear_vs_observed{SUF}.pdf') as pdf:
    for k in ['wasp39'] + TRAIN:
        m = V[k]
        ng = m.shape[0]
        lam = LAM[k]
        lm = np.where(fitm[None, :]*(np.abs(rows - 15) <= 3)[:, None], lam, 0.)
        ir, ic = np.unravel_index(np.argmax(lm), lm.shape)
        if not (1 <= ir < NR - 1 and PAD <= ic < NC - PAD):
            ic = np.clip(ic, PAD, NC - PAD - 1)
        tf = jnp.linspace(0.05, ng, 80)
        Sf, Qf = model_t(jnp.asarray(lam), tf)
        Sf, Qf = np.asarray(Sf), np.asarray(Qf)
        Xf = recorded(Sf)
        Xshared = recorded(Qf)
        tk = np.arange(1., ng + 1.)
        tk[0] += tau
        Qk = lam[None]*tk[:, None, None]
        Sk = np.asarray(model_t(jnp.asarray(lam), jnp.asarray(tk))[0])
        Xk = recorded(Sk)
        fig, ax = plt.subplots(3, 3, figsize=(10.5, 9.2), sharex=False)
        for a_i, dr in enumerate((1, 0, -1)):
            for a_j, dc in enumerate((-1, 0, 1)):
                a = ax[a_i, a_j]
                i, j = ir + dr, ic + dc
                top = max(Qk[:, i, j].max(), m[:, i, j].max())*1.08
                a.plot([0, top/1e3], [0, top/1e3], color=INK2, lw=0.9, ls=':', label='linear')
                a.plot(Qf[:, i, j]/1e3, Xshared[:, i, j]/1e3, color=ORANGE, lw=1.3, ls='--', label='curve only')
                a.plot(Qf[:, i, j]/1e3, Xf[:, i, j]/1e3, color=BLUE, lw=1.8, label='model')
                a.plot(Qk[:, i, j]/1e3, m[:, i, j]/1e3, 'o', ms=4.5, color='#22211f', label='observed')
                a.set_xlim(0, top/1e3)
                a.set_ylim(0, top/1e3*1.02)
                mid = (dr == 0) and (dc == 0)
                a.set_title(f'row {rows[i]}, col {cols[j]}' + ('  (brightest)' if mid else ''))
                if a_i == 2:
                    a.set_xlabel('linear counts, model light x time (kDN)')
                if a_j == 0:
                    a.set_ylabel('observed counts (kDN)')
                if mid:
                    a.legend(loc='upper left', fontsize=8)
                if mid:
                    for sp in ('left', 'bottom'):
                        a.spines[sp].set_linewidth(1.6)
        fig.suptitle(f'{NICE[k]}: {ng} groups', x=0.02, ha='left', fontsize=12)
        fig.tight_layout()
        pdf.savefig(fig, dpi=120)
        if k == 'wasp39':
            fig.savefig(DOC/f'linear_vs_observed_wasp39{SUF}.png', dpi=120)
        plt.close(fig)
        mid = np.abs(m[:, ir, ic] - Xk[:, ir, ic])
        adj = np.abs(np.array([m[:, ir + a0, ic + b0] - Xk[:, ir + a0, ic + b0] for a0, b0 in ((1, 0), (-1, 0), (0, 1), (0, -1))]))
        misses[k] = (rows[ir], cols[ic], np.median(mid), mid.max(), np.median(adj), adj.max(), m[:, ir, ic].max())
        log(f'{k:11s}: brightest row {rows[ir]}, col {cols[ic]}, max {m[:, ir, ic].max()/1e3:5.1f} kDN; model minus data at that pixel, median {np.median(mid):5.0f}, max {mid.max():5.0f} DN; four neighbours median {np.median(adj):5.0f}, max {adj.max():5.0f} DN')
# 2. maps
extent = [cols[0] - 0.5, cols[-1] + 0.5, rows[0] - 0.5, rows[-1] + 0.5]
tot = np.max([V[k].max(0) for k in TRAIN], axis=0)
Qmax = np.max([LAM[k]*V[k].shape[0] for k in TRAIN if k != 'kepler51'], axis=0)
gw = float(np.exp(h_[6]))
reached = Qmax > Q_p - 1.5*gw             # the gate has opened somewhat in at least one visit
# one coefficient per pixel from each pixel's own lamp ramp: same shape, scaled
gfun = lambda x: sum(ELOW[n]*(x/SC)**(n + 1) for n in range(3))
xs = np.linspace(100, 2e4, 800)
glob_1 = xs[np.argmax(np.abs(xs/(xs*(1 + gfun(xs))) - 1) > 0.01)]


def lamp_coeff(m):
    Xl, rt = lamp_arrays(m)
    A = np.full((32, 512), np.nan)
    Rch = Xl[-1].copy()
    for r_ in range(32):
        for cc in cols:
            g = np.nonzero((Xl[:, r_, cc] < XLAMP) & (tL >= 3))[0]
            if len(g) < 20 or rt[r_, cc] < 15 or Xl[g[-1], r_, cc] < 5e3:
                continue
            x1 = Xl[g, r_, cc]
            X_ = x1*gfun(x1)
            P_ = np.c_[np.ones(len(g)), tL[g], X_]
            co = np.linalg.lstsq(P_, x1, rcond=None)[0]
            A[r_, cc] = -co[2]
    return A, Rch


ALL, reachL = lamp_coeff(mL)
EPS = [lamp_coeff(d_[k].astype(float))[0] for k in EP]
Ar_ = ALL[np.ix_(rows, cols)]
Ee = [e_[np.ix_(rows, cols)] for e_ in EPS]
good = np.isfinite(Ar_) & np.isfinite(Ee[0]) & np.isfinite(Ee[2]) & inside
log(f'one coefficient per pixel, lamp below 20 kDN (1 = the shared curve): pixels {good.sum()}; median {np.nanmedian(Ar_[good]):.3f}, sd {np.nanstd(Ar_[good]):.3f}, 16-84% {np.percentile(Ar_[good], 16):.3f} {np.percentile(Ar_[good], 84):.3f}')
log(f'  repeat between epochs 2024 and 2026: r {np.corrcoef(Ee[0][good], Ee[2][good])[0, 1]:+.3f}; difference sd {np.std(Ee[0][good] - Ee[2][good]):.3f}, so noise per epoch {np.std(Ee[0][good] - Ee[2][good])/np.sqrt(2):.3f}, mean of 3 about {np.std(Ee[0][good] - Ee[2][good])/np.sqrt(6):.3f}')
for lo, hi in ((10, 14), (14, 17), (17, 21)):
    m_ = good & ((rows >= lo) & (rows < hi))[:, None]
    log(f'  rows {lo}-{hi - 1}: median {np.median(Ar_[m_]):.3f}, sd {np.std(Ar_[m_]):.3f}, n {m_.sum()}')
xq = np.linspace(100, 3e4, 1500)
x1pc = np.full(Ar_.shape, np.nan)
for i_, j_ in zip(*np.nonzero(np.isfinite(Ar_))):
    dev = np.abs(Ar_[i_, j_]*gfun(xq)/(1 + Ar_[i_, j_]*gfun(xq)))
    k_ = np.argmax(dev > 0.01)
    x1pc[i_, j_] = xq[k_] if dev[k_] > 0.01 else np.nan
log(f'count where the shared curve departs by 1%: {glob_1/1e3:.2f} kDN; per pixel: median {np.nanmedian(x1pc[inside])/1e3:.2f}, 16-84% {np.nanpercentile(x1pc[inside], 16)/1e3:.2f} {np.nanpercentile(x1pc[inside], 84)/1e3:.2f} kDN')
q_show = np.where(reached, Q_p, np.nan)
for lab, m_ in (('row 15', rows == 15), ('rows 14, 16', (rows == 14) | (rows == 16)), ('rows 13, 17', (rows == 13) | (rows == 17))):
    v = q_show[m_][:, PAD:-PAD]
    log(f'onset {lab}: constrained {np.isfinite(v).sum()}/{v.size}; median {np.nanmedian(v)/1e3 if np.isfinite(v).any() else float("nan"):.1f}, sd {np.nanstd(v)/1e3 if np.isfinite(v).any() else float("nan"):.2f} kDN')
fig, ax = plt.subplots(4, 1, figsize=(11.5, 11.6), sharex=True)


def show(a, img, title, cmap, label, vmin=None, vmax=None):
    im = a.imshow(img, origin='lower', extent=extent, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
    a.set_title(title)
    a.set_ylabel('row')
    a.grid(False)
    a.axvline(C0 - 0.5, color=INK2, lw=0.8, ls=':')
    a.axvline(C1 - 0.5, color=INK2, lw=0.8, ls=':')
    fig.colorbar(im, ax=a, label=label, pad=0.01)


cmB = plt.get_cmap('Blues').copy()
cmB.set_bad('#eeeeea')
cmD = plt.get_cmap('RdBu_r').copy()
cmD.set_bad('#eeeeea')
show(ax[0], tot/1e3, 'Highest observed counts in any training visit', cmB, 'kDN', 0, 60)
show(ax[1], q_show/1e3, f'Light level where sharing starts (onset, per pixel; gate width {gw/1e3:.1f} kDN). Grey: never reached, so not constrained', cmB, 'kDN of collected light', np.nanpercentile(q_show, 2)/1e3, np.nanpercentile(q_show, 98)/1e3)
show(ax[2], x1pc/1e3, f'Own lamp ramp: count where the pixel departs from linear by 1% (shared curve: {glob_1/1e3:.2f} kDN). Grey: lamp too faint', cmD, 'kDN', glob_1/1e3 - 2.5, glob_1/1e3 + 2.5)
show(ax[3], Ar_, 'Own lamp ramp: one non-linearity coefficient per pixel (1 = shared curve). Grey: lamp too faint', cmD, 'coefficient', 0.5, 1.5)
ax[3].set_xlabel('column')
fig.tight_layout()
fig.savefig(DOC/f'maps{SUF}.png', dpi=130)
plt.close(fig)
(OUT/f'plots{SUF}.txt').write_text('\n'.join(lines) + '\n')
