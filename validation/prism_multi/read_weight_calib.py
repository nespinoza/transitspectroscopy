"""Read weights calibrated on training transits: how much depth error each read of a pixel carries, by its level.

Intuition. When the star dims by a fraction delta, every read of a pixel (the zero group and each group difference) has
to dim by the same delta, because each read counts the same light. If the response is slightly wrong around the levels
a read spans, that read dims by delta (1 + eta) instead, and a depth measured from it alone is off by eta delta.
Version 3 weighed the reads with a stand-in for eta: how well the response matches other stars' ramps at each level
(the leftover, a static error of the level, not of its change). Here eta is measured where it matters, on the transits
of training visits (WASP-39 and every held-out TRAPPIST-1 visit stay out):
  - a unit is the pixels of one column that share a source's weights (version 3's grow 5x3 region) or one pixel with
    its own weights. For each unit and read k, S_k(t) is the sum of its pixels' linearised reads, exactly as version 3
    makes them: the zero group with each pixel's f_p, minus the rows' reset level (faint columns of the same blocks),
    divided by a; the group differences with the flows and f_p. Flagged group differences are left out.
  - x(t) = ln(W(t)/median), W the white light of every other unit of the visit. Each read: ln S_k = c0 + c1 t + c2 t^2
    + s_k x(t) over the blocks (the settling at the start, and blocks whose white light is > 12 % off its median, data
    losses, left out). s_k = 1 + eta_k + (anything the whole unit shares: its chromatic depth, a flare, the trace
    moving), so the differences between a unit's reads are the differences of their eta. W shares no noise with the
    unit: with the unit's own whole ramp as the yardstick the zero group's reset noise leaked into it (+15 % in
    TRAPPIST-1's faint zero groups). The quadratic keeps slow ramps from acting as leverage.
  - the eta of a read are not observable alone, only differences within a unit. A random-effects model gives their
    spread by read type and level: s_(u,k) = g_u + mu_t(X_k) + eta_(u,k) + noise, eta ~ N(0, sig_t(X_k)^2), g_u free
    per unit (profiled), noise from photon + read noise of each block times a fitted excess per visit (REML).
What a depth needs is then the read's error on the transit's change: delta sig_t(X_k) c_k (c_k its charge) against its
noise on that change, noise_k sqrt(1/N_in + 1/N_out). Version 3 compared the leftover x c_k against noise_k / sqrt(N):
the same response term without delta, and a noise term that ignores how much of the visit is in transit.

Stages (from validation/, PYTHONPATH=prism_multi, PRISM_ARCHIVE=1):
  python prism_multi/read_weight_calib.py pool                list the calibration visits
  python prism_multi/read_weight_calib.py measure <visit|all> per-unit per-read light curves -> calib/<visit>.npz
  python prism_multi/read_weight_calib.py fit [t1|others|all] the random-effects fit -> calib/fit_t1.npz, fit_others.npz
  python prism_multi/read_weight_calib.py apply <visit ...>   calibrated weights for a target (TRAPPIST-1 visits use fit_t1,
                                                              others fit_others) -> pipeline/<visit>/zcal_scheme.npz; ratio
                                                              depths against versions 2 and 3
  python prism_multi/flag_pipeline_fit.py spec_zcal <visit>   emcee fits of the calibrated scheme ('version 4')
  python prism_multi/read_weight_calib.py compare <visit ...> emcee depths of versions 2, 3, 4 (SOSS for WASP-39)
  python prism_multi/read_weight_figures.py [measure eta weights results]   the report's figures
Products: runs/prism_multi/pipeline/calib/
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

import flag_pipeline as FPL
import flag_pipeline_pixel as PX
import flow_law as FL
import joint_depletion as JD
import spill_flag_test as SF
import spill_law2 as S2
import transit_test_bestmodel as TB
import zero_group_model as ZG

OUT = Path('runs/prism_multi/pipeline/calib')
OUT.mkdir(parents=True, exist_ok=True)
FAINT_MAX = 600.0           # DN of light after the zero group in every row: a faint column for the rows' reset level
TOP_MIN = 2e3               # own units: pixels whose median ramp reaches at least this level
SKIP_S = 900.0              # seconds at the start of a visit left out (settling); at least the first block
ROWS = np.arange(2, 22)     # extraction rows used (the flows need neighbours)
NOT_CALIB = ('wd1856534', '2massj03283351', 'ross458c', 'simpj013656509', 'vzzpsc', '2masswj1047539', 'vhs1256b')


def centre(Xmed):
    """flux-weighted row of the light after the zero group, median over columns 150-400"""
    g = (Xmed[-1] - Xmed[0])[:, 150:400].clip(0)
    rows = np.arange(g.shape[0])[:, None]
    s = g.sum(0)
    return float(np.median(((g*rows).sum(0)/np.maximum(s, 1))[s > 2000]))


def pool(verbose=True):
    """calibration visits: training visits at the usual trace position (within 0.25 rows of the median centre, as the
    f_p training), without WASP-39, the held-out TRAPPIST-1 visits (JD.HELD) and visits with too few integrations"""
    vf = FL.visit_files()
    f = OUT/'centres.json'
    cen = json.loads(f.read_text()) if f.exists() else {}
    for v in vf:
        if v not in cen:
            cen[v] = centre(FL.levels(v, vf)[0])
    f.write_text(json.dumps(cen, indent=0))
    med = np.nanmedian(list(cen.values()))
    out = []
    for v in sorted(vf):
        why = ('held out' if v.startswith(JD.HELD) else 'not a transit target' if v.startswith(NOT_CALIB)
               else 'no centre (faint)' if not np.isfinite(cen[v])
               else f'off-centre ({cen[v]:.2f})' if abs(cen[v] - med) >= 0.25 else '')
        if verbose:
            print(f'  {v:40s} centre {cen[v]:6.2f}  {why or "calibration"}')
        if not why:
            out.append(v)
    if verbose:
        print(f'{len(out)} calibration visits of {len(vf)} (median centre {med:.2f})')
    return out, vf


def source_of(R0, src):
    """(rr, cc) of the pixel whose weights each pixel uses (zero_group_model.inherit with sources)"""
    R, C = R0.shape
    off = [(dr, dc) for dr in range(-2, 3) for dc in range(-1, 2)]
    q = np.where(src, R0 + 1e9, R0)
    pad = np.pad(q, ((2, 2), (1, 1)), constant_values=-np.inf)
    j = np.argmax(np.stack([pad[2 + dr:2 + dr + R, 1 + dc:1 + dc + C] for dr, dc in off]), 0)
    rr = np.arange(R)[:, None] + np.array([o[0] for o in off])[j]
    cc = np.arange(C)[None] + np.array([o[1] for o in off])[j]
    own = ~src[rr, cc]
    return np.where(own, np.arange(R)[:, None], rr), np.where(own, np.arange(C)[None], cc)


def units(Xmed, flag, src, bad):
    """the calibration units: list of (pixels (rows, cols), source (r, c), is_region, available reads (K+1,) bool)"""
    K = flag.shape[0]
    rr, cc = source_of(Xmed[0], src)
    use = np.zeros(Xmed.shape[1:], bool)
    use[ROWS[:, None], np.arange(16, 501)[None]] = True
    use &= ~bad
    use[:, FL.HOT] = False
    groups = {}
    for r, c in zip(*np.where(use)):
        s = (int(rr[r, c]), int(cc[r, c]))
        region = bool(src[s])
        if not region and Xmed[K, r, c] < TOP_MIN:
            continue
        groups.setdefault((int(c), s) if region else (int(c), (int(r), int(c))), []).append((r, c))
    out = []
    for (c, s), px in groups.items():
        pr, pc = np.array(px).T
        avail = np.concatenate([[True], ~flag[:, pr, pc].any(1)])
        if avail.sum() >= 2:
            out.append((pr, pc, s, bool(src[s]), avail))
    return out


def reset_level(X, Xmed, bad):
    """(nb, 24) the rows' reset level per block, from faint columns (zero group minus its light, estimated from the
    light after it), relative to the visit median; columns with light < FAINT_MAX DN in every row"""
    K = X.shape[1] - 1
    light = Xmed[K] - Xmed[0]
    faint = (light.max(0) < FAINT_MAX) & ~bad.any(0)
    faint[:8] = faint[504:] = False
    faint[FL.HOT] = False
    if faint.sum() < 16:
        return None, int(faint.sum())
    L = X[:, 0][..., faint] - (X[:, K][..., faint] - X[:, 0][..., faint])/K
    b = np.median(L, axis=2)
    return b - np.median(b, 0)[None], int(faint.sum())


def measure(v, vf):
    t0 = time.time()
    files = vf[v]
    Xmed, nint = FL.levels(v, vf)
    Xmed = Xmed.astype(float)
    bad = TB.bad_mask(Xmed) | FL.dq_bad(files)
    M, fl, _ = FPL.masks(Xmed)
    flag, src = M['grow'], fl.any(0)
    K = flag.shape[0]
    okm = S2.valid_groups(Xmed)
    a = ZG.zero_ratio(Xmed)
    fpa, fcap = PX.fpix('0.003')
    U = units(Xmed, flag, src, bad)
    XX, T, NI = [], [], []
    for i, f in enumerate(files):
        z = np.load(f)
        h = json.loads(str(z['header']))
        R = (z['blk'] - z['bgblk'][:, :, None])[:, :, FL.RW]
        XX.append(TB.fix(FL.level_of(R, 1), bad[None, None]).astype(np.float32))
        T.append(z['mid_time'])
        NI.append(z['nint_block'] if 'nint_block' in z.files else np.full(len(R), int(z['block'])))
        del R
    X = np.concatenate(XX)
    del XX
    t, ni = np.concatenate(T), np.concatenate(NI)
    tint = float(h['TGROUP'])*(int(h['NGROUPS']) + 1)
    beta, nfaint = reset_level(X, Xmed, bad)
    Y = PX.resp_pix(X, fpa, fcap)                               # each pixel's own response (f_p, prior 0.003)
    Z = (Y[:, 0] - (beta[:, :, None] if beta is not None else 0))/a
    G = np.diff(Y, axis=1)
    del Y
    failed = np.zeros(len(X), bool)
    for b in range(len(X)):                                     # the flows, validity fixed from the median ramp
        try:
            G[b] -= S2.redistribution(X[b].astype(float), okm).astype(np.float32)
        except ValueError as err:                               # the trace-profile fit of a block can fail: drop it
            failed[b] = True
            print(f'  {v} block {b}: flows failed ({err}); block left out', flush=True)
    del X
    Ym = SF.resp(SF.TH_M2, Xmed)
    Gm = np.diff(Ym, axis=0)
    nu = len(U)
    S = np.full((len(t), nu, K + 1), np.nan, np.float32)
    S0raw = np.zeros((len(t), nu), np.float32)                  # zero group with the rows' reset level left in
    var1 = np.full((nu, K + 1), np.nan)                         # per-integration noise variance of each read's sum
    lev = np.zeros((nu, K + 1))
    info = np.zeros((nu, 6), int)                               # column, source row, source col, region, npix, ntop
    for j, (pr, pc, s, reg, av) in enumerate(U):
        S[:, j, 0] = Z[:, pr, pc].sum(1)
        S0raw[:, j] = S[:, j, 0] + (beta[:, pr].sum(1)/a if beta is not None else 0)
        var1[j, 0] = ((ZG.KTC**2 + Ym[0, pr, pc].clip(0))/a**2).sum()
        for k in range(K):
            if av[k + 1]:
                S[:, j, k + 1] = G[:, k, pr, pc].sum(1)
                var1[j, k + 1] = (2*FPL.RN**2 + Gm[k, pr, pc].clip(0)).sum()
        lev[j] = Xmed[:, s[0], s[1]]
        info[j] = (pc[0], s[0], s[1], reg, len(pr), 0)
    gap = np.diff(t, prepend=t[0])*86400
    keep = ((t - t[0])*86400 >= max(SKIP_S, tint*ni[0]*0.99)) & ~failed
    np.savez_compressed(OUT/f'{v}.npz', S=S, S0raw=S0raw, var1=var1.astype(np.float32), lev=lev.astype(np.float32), info=info,
                        t=t, ni=ni, keep=keep, a=a, nint=nint, nfaint=nfaint, K=K, beta=beta if beta is not None else 0,
                        centre=centre(Xmed))
    print(f'{v}: {len(t)} blocks ({keep.sum()} kept, ~{np.median(ni):.0f} integrations, '
          f'{np.median(gap[1:])/60:.1f} min), {nu} units ({info[:, 3].sum()} region), K={K}, a={a:.4f}, '
          f'{nfaint} faint columns, {time.time() - t0:.0f} s', flush=True)


# ------------------------------------------------------------------------------------------- slopes and the fit
def slopes(q, own_x=False):
    """per unit and read: slope s of ln S_k on x with c0 + c1 t (photon-noise weights), its variance, the fit's
    chi2/dof, and the light range; a unit's block is used only if all its read sums are positive.
    x = ln(W/median), W the visit's white light: the whole ramps of all its units, leaving the unit out. Not the
    unit's own whole ramp (own_x=True, the first version): that holds the read's own noise, and where a read's noise
    rivals the light change (the zero group's reset noise in faint pixels) the slope is biased up by
    f_k var(noise_k)/var(x), +10-20 % for TRAPPIST-1's faint zero groups. W shares no noise with the unit; a light
    change of the unit that W does not follow (a chromatic depth, a flare, the trace moving) is the same for every read
    of the unit and goes into the unit's common slope."""
    S = q['S'][q['keep']].astype(float)
    t = q['t'][q['keep']]
    ni = q['ni'][q['keep']].astype(float)
    nb, nu, K1 = S.shape
    if nb < 6:
        nan = np.full((nu, K1), np.nan)
        return nan, nan.copy(), nan.copy(), np.zeros(nu)
    tau = (t - t.mean())/max(np.ptp(t), 1e-9)
    av = np.isfinite(S[0])                                         # (nu, K1)
    Sz = np.where(av[None], S, 0.0)
    tot = Sz.sum(2)
    ok = (np.where(av[None], S, 1.0) > 0).all(2) & (tot > 0)       # (nb, nu)
    Wall = tot.sum(1)                                              # blocks whose white light is far from its median
    ok &= (np.abs(Wall/np.median(Wall) - 1) < WCUT)[:, None]       # are data losses (ph2_04102 ends at -86 %), not light
    if own_x:
        ref = tot
    else:
        W = np.where(ok, tot, 0).sum(1)
        ref = W[:, None] - tot                                     # the white light without the unit
    ref = np.where(ok & (ref > 0), ref, 1.0)
    med = np.array([np.median(ref[ok[:, j], j]) if ok[:, j].sum() else 1.0 for j in range(nu)])
    x = np.where(ok, np.log(ref/med[None]), 0.0)
    y = np.where(ok[..., None] & av[None], np.log(np.where(Sz > 0, Sz, 1)), 0.0)
    w = np.where(ok[..., None] & av[None], ni[:, None, None]*Sz**2/np.where(av, q['var1'], 1)[None], 0.0)
    T = np.repeat(tau[:, None], nu, 1)
    A = np.stack([np.ones((nb, nu)), T, T**2, x], -1)              # (nb, nu, 4): a quadratic trend, so that slow
    npar = A.shape[-1]                                             # ramps do not act as leverage, then the light
    ATA = np.einsum('bud,buk,bue->ukde', A, w, A)
    ATy = np.einsum('bud,buk,buk->ukd', A, w, y)
    use = (ok.sum(0) >= 7)[:, None] & av
    ATA = np.where(use[..., None, None], ATA, np.eye(npar))
    Ci = np.linalg.inv(ATA)
    bb = np.einsum('ukde,uke->ukd', Ci, ATy)
    res = y - np.einsum('bud,ukd->buk', A, bb)
    chi = (w*res**2).sum(0)/np.maximum(ok.sum(0) - npar, 1)[:, None]
    s = np.where(use, bb[..., -1], np.nan)
    vs = np.where(use, Ci[..., -1, -1], np.nan)
    chi = np.where(use, chi, np.nan)
    rng = np.array([np.ptp(x[ok[:, j], j]) if ok[:, j].sum() else 0.0 for j in range(nu)])
    return s, vs, chi, rng


KZ = np.array([0, 5e3, 10e3, 20e3, 30e3])                     # knots of the zero group's curves (its top level)
KG = np.array([0, 10e3, 20e3, 30e3, 40e3, 50e3])              # knots of the group differences' curves (top level)
GREF = 2                                                      # mu of the group differences is 0 at KG[GREF] (20 kDN)
WCUT = 0.12                                                   # white light beyond +-12 % of its median: data loss
MU_PRIOR = 2.0                                                # weak prior on the mean offsets mu (%): conditioning only


def gather(visits=None):
    """every unit of the measured visits: slopes, noise, levels, charges"""
    files = sorted(OUT.glob('*.npz'))
    names = [f.stem for f in files if f.stem not in ('fit',) and (visits is None or f.stem in visits)]
    rows = []
    K1 = 0
    for iv, v in enumerate(names):
        q = dict(np.load(OUT/f'{v}.npz'))
        if q['keep'].sum() < 6:
            continue
        s, vs, chi, rng = slopes(q)
        S = q['S'][q['keep']].astype(float)
        c = np.nanmedian(S, 0)
        ok = np.isfinite(s).sum(1) >= 2
        rows.append(dict(v=np.full(ok.sum(), iv), s=s[ok], vs=vs[ok], lev=q['lev'][ok].astype(float), c=c[ok],
                         info=q['info'][ok], rng=rng[ok], name=v))
        K1 = max(K1, s.shape[1])
    pad = lambda a, fill: np.concatenate([np.pad(a, ((0, 0), (0, K1 - a.shape[1])), constant_values=fill)])  # noqa: E731
    D = dict(names=names,
             v=np.concatenate([r['v'] for r in rows]),
             s=np.concatenate([pad(r['s'], np.nan) for r in rows]),
             vs=np.concatenate([pad(r['vs'], np.nan) for r in rows]),
             lev=np.concatenate([pad(r['lev'], np.nan) for r in rows]),
             c=np.concatenate([pad(r['c'], np.nan) for r in rows]),
             info=np.concatenate([r['info'] for r in rows]),
             rng=np.concatenate([r['rng'] for r in rows]))
    D['m'] = np.isfinite(D['s'])
    return D


def hat(X, knots):
    """(…, nknots) weights with sum_j w_j a_j = np.interp(X, knots, a) for any a (clamped outside the knots)"""
    Xc = np.clip(X, knots[0], knots[-1])
    j = np.clip(np.searchsorted(knots, Xc, side='right') - 1, 0, len(knots) - 2)
    t = (Xc - knots[j])/(knots[j + 1] - knots[j])
    W = np.zeros(X.shape + (len(knots),))
    np.put_along_axis(W, j[..., None], (1 - t)[..., None], -1)
    np.put_along_axis(W, (j + 1)[..., None], t[..., None], -1)
    return W


def model(D):
    """the random-effects likelihood (REML, unit offsets profiled) as jax functions of a flat parameter vector; the data
    go in as arguments (closing over large arrays makes XLA fold them as constants, which takes minutes)"""
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
    nv = int(D['v'].max()) + 1
    isz = np.zeros(D['m'].shape, bool)
    isz[:, 0] = True
    Xl = np.where(D['m'], D['lev'], 0.0)
    d = dict(m=jnp.asarray(D['m']), s=jnp.asarray(np.where(D['m'], D['s'], 0.0)),
             vs=jnp.asarray(np.where(D['m'], D['vs'], 1.0)), BZ=jnp.asarray(hat(Xl, KZ)), BG=jnp.asarray(hat(Xl, KG)),
             c0=jnp.asarray(np.abs(D['c'][:, 0]).clip(1.0)), npx=jnp.asarray(D['info'][:, 4].astype(float)),
             reg=jnp.asarray(D['info'][:, 3].astype(bool)), vi=jnp.asarray(D['v']), isz=jnp.asarray(isz))
    nz, ng = len(KZ), len(KG)
    sl = {}
    i = 0
    for k, n in (('lsZo', nz), ('lsGo', ng), ('lsZr', nz), ('lsGr', ng), ('muZo', nz), ('muGo', ng), ('muZr', nz),
                 ('muGr', ng), ('lsb', 1), ('mb', 1), ('lkz', 1), ('lk', nv)):
        sl[k] = slice(i, i + n)
        i += n
    npar = i

    def parts_(p, d):
        q = {k: p[v_] for k, v_ in sl.items()}
        reg, isz = d['reg'][:, None], d['isz']
        Z = lambda a: jnp.einsum('nkj,j->nk', d['BZ'], a)     # noqa: E731  (np.interp on the fixed levels)
        Gf = lambda a: jnp.einsum('nkj,j->nk', d['BG'], a)    # noqa: E731
        up = lambda th: jnp.cumsum(jnp.exp(th))                # noqa: E731  non-decreasing with level
        sig = jnp.where(isz, jnp.where(reg, Z(up(q['lsZr'])), Z(up(q['lsZo']))),
                        jnp.where(reg, Gf(up(q['lsGr'])), Gf(up(q['lsGo']))))
        muGo = q['muGo'] - q['muGo'][GREF]                     # mu in % (scaled for the optimiser)
        muGr = q['muGr'] - q['muGr'][GREF]
        mu = 0.01*jnp.where(isz, jnp.where(reg, Z(q['muZr']), Z(q['muZo'])), jnp.where(reg, Gf(muGr), Gf(muGo)))
        sb2 = jnp.exp(2*q['lsb'][0])
        add_v = jnp.where(isz, (d['npx']*sb2/d['c0']**2)[:, None], 0.0)
        add_m = jnp.where(isz, (-d['npx']*10*q['mb'][0]/d['c0'])[:, None], 0.0)     # mb in units of 10 DN
        kap = jnp.exp(q['lk'])[d['vi']][:, None]*jnp.where(isz, jnp.exp(q['lkz'][0]), 1.0)
        var = sig**2 + kap*d['vs'] + add_v
        return mu + add_m, var

    def nll_(p, d):
        mean, var = parts_(p, d)
        m = d['m']
        w = jnp.where(m, 1/var, 0.0)
        r = jnp.where(m, d['s'] - mean, 0.0)
        sw = w.sum(1)
        g = (w*r).sum(1)/sw
        out = jnp.where(m, jnp.log(var), 0.0).sum(1) + jnp.log(sw) + (w*(r - g[:, None])**2).sum(1)
        mus = jnp.concatenate([p[sl[k]] for k in ('muZo', 'muGo', 'muZr', 'muGr')])
        return 0.5*out.sum() + 0.5*jnp.sum((mus/MU_PRIOR)**2)

    jn, jg, jp, jh = jax.jit(nll_), jax.jit(jax.value_and_grad(nll_)), jax.jit(parts_), jax.jit(jax.hessian(nll_))
    p0 = np.zeros(npar)
    for k in ('lsZo', 'lsGo', 'lsZr', 'lsGr'):                  # increments of the non-decreasing sigma
        p0[sl[k]] = np.log(0.002)
    p0[sl['lsb']] = np.log(13.0)
    p0[sl['lk']] = np.log(0.7)
    def vg(p):
        v_, g_ = jg(p, d)
        return float(v_), np.asarray(g_)
    return dict(nll=lambda p: float(jn(p, d)), vg=vg,
                parts=lambda p: tuple(np.asarray(a) for a in jp(p, d)), hess=lambda p: np.asarray(jh(p, d)),
                sl=sl, p0=p0)


def fit(visits=None, tag='fit'):
    from scipy.optimize import minimize
    D = gather(visits or set(pool(verbose=False)[0]))
    M = model(D)
    t0 = time.time()
    r = minimize(M['vg'], M['p0'], jac=True, method='L-BFGS-B', options=dict(maxiter=20000, maxfun=40000))
    cov = np.linalg.pinv(M['hess'](r.x))
    print(f'{tag}: {r.message}, -logL {r.fun:.1f}, {r.nit} iterations, {time.time() - t0:.0f} s; {len(D["s"])} units, '
          f'{D["m"].sum()} reads, {len(np.unique(D["v"]))} visits')
    np.savez(OUT/f'{tag}.npz', x=r.x, cov=cov, sl=np.array({k: (v.start, v.stop) for k, v in M['sl'].items()},
                                                              dtype=object), KZ=KZ, KG=KG, names=np.array(D['names']))
    return D, r.x, cov, M


# ------------------------------------------------------------------------------- calibrated weights for a target visit
def curves(path=None):
    """the fitted curves: sig[(type, region)](X), mu[(type, region)](X), bias offset sd and mean (DN per pixel), and
    the median noise excess of the calibration visits"""
    q = np.load(path or OUT/'fit.npz', allow_pickle=True)
    x, sl = q['x'], q['sl'].item()
    g = lambda k: x[sl[k][0]:sl[k][1]]                                  # noqa: E731
    kn = {'Z': KZ, 'G': KG}
    sig, mu = {}, {}
    for t in ('Z', 'G'):
        for reg, tag in ((False, 'o'), (True, 'r')):
            ls, m_ = g(f'ls{t}{tag}'), 0.01*g(f'mu{t}{tag}')
            if t == 'G':
                m_ = m_ - m_[GREF]
            sig[(t, reg)] = (lambda X, v=np.cumsum(np.exp(ls)), k=kn[t]: np.interp(X, k, v))
            mu[(t, reg)] = (lambda X, m_=m_, k=kn[t]: np.interp(X, k, m_))
    return dict(sig=sig, mu=mu, sb=float(np.exp(g('lsb')[0])), mb=10*float(g('mb')[0]),
                kappa=float(np.median(np.exp(g('lk')))), kappa_z=float(np.exp(g('lkz')[0])))


def cal_weights(Xmed, flag, src, a, delta, nshape, C=None, unit_level=True):
    """(K+1, R, C) normalised read weights for each pixel: every unit (the pixels of one column that share a source, or a
    pixel with its own weights, as in the calibration) gets 1/var_k with
        var_k = (delta sig_t(X_k) c_k)^2 + kappa noise_k^2 / nshape + [zero group] delta^2 (npix sb^2 + (npix mb)^2)
    c_k the unit's charge per integration, X_k the levels of its source, noise_k^2 its per-integration variance and
    nshape = integrations per block x sum over blocks of (transit shape - mean)^2 (the depth's noise leverage).
    Flagged group differences (in any pixel of the unit) get no weight."""
    C = C or curves()
    K = flag.shape[0]
    Y = SF.resp(SF.TH_M2, Xmed)
    Gm = np.diff(Y, axis=0)
    ch = np.concatenate([Y[:1]/a, Gm])
    n2 = np.concatenate([((ZG.KTC**2 + Y[0].clip(0))/a**2)[None], 2*FPL.RN**2 + Gm.clip(0)])
    rr, cc = source_of(Xmed[0], src)
    region = src[rr, cc]
    om = np.zeros((K + 1,) + Xmed.shape[1:])
    keys = {}
    for r, c in zip(*np.where(np.ones(Xmed.shape[1:], bool))):
        key = (c, rr[r, c], cc[r, c]) if region[r, c] else (c, r, c)
        keys.setdefault(key, []).append((r, c))
    for (c, sr, sc), px in keys.items():
        pr, pc = np.array(px).T
        b = budget(Xmed[:, sr, sc], ch[:, pr, pc].sum(1), n2[:, pr, pc].sum(1), len(pr),
                   np.concatenate([[True], ~flag[:, pr, pc].any(1)]), bool(src[sr, sc]) and unit_level, delta,
                   nshape, C)
        om[:, pr, pc] = b['w'][:, None]
    return om


def budget(X, chg, nn, npix, avail, reg, delta, nshape, C):
    """one unit's error budget per read on the transit's change (DN per integration): response delta sig c, noise
    sqrt(kappa noise^2 / nshape), the zero group's bias offset delta sqrt(npix sb^2 + (npix mb)^2); weights 1/var"""
    K1 = len(X)
    resp = np.array([delta*C['sig'][('Z' if k == 0 else 'G', reg)](X[k])*chg[k] for k in range(K1)])
    noise = np.sqrt(C['kappa']*nn/nshape)
    noise[0] *= np.sqrt(C.get('kappa_z', 1.0))
    add = np.zeros(K1)
    add[0] = delta*np.sqrt(npix*C['sb']**2 + (npix*C['mb'])**2)
    var = resp**2 + noise**2 + add**2
    w = np.where(avail, 1/np.maximum(var, 1e-12), 0)
    return dict(X=X, charge=chg, resp=resp, noise=noise, add=add, sig=np.sqrt(var), avail=avail, w=w/w.sum())


def target_fit(v):
    """the rule, fixed before any validation: a target uses the training visits of its own star where there are at least
    ten of them (TRAPPIST-1: 17), else every other usual-position star"""
    return OUT/('fit_t1.npz' if v.startswith('trappist1') else 'fit_others.npz')


def target_info(v):
    """the target's white-light depth and the transit shape's noise leverage (integrations per block x
    sum (shape - mean)^2 over the fitted blocks)"""
    import flag_pipeline_fit as P
    D = P.load(v)
    A, sel = P.ratio_design(v, D)
    sh = A[:, -1]
    wp = json.loads(str(np.load(P.OUT/v/'white_mcmc.npz')['par']))
    nblk = int(np.load(SF.block_files(v)[0])['block'])
    return float(wp['rp']**2), float(nblk*((sh - sh.mean())**2).sum()), D


def scheme_cal(v, tag='zcal', C=None, unit_level=True):
    """version 3 with the calibrated weights: zcal_scheme.npz (same layout as zero_scheme.npz)"""
    import flag_pipeline_fit as P
    z = np.load(P.OUT/v/'extract.npz')
    Xmed = z['Xmed'].astype(float)
    q = np.load(P.OUT/v/'extract_dy.npz')
    cols, dY = q['cols'], q['dY']
    M, fl, _ = FPL.masks(Xmed)
    flag, src = M['grow'], fl.any(0)
    a = ZG.zero_ratio(Xmed)
    delta, nshape, _ = target_info(v)
    om = cal_weights(Xmed, flag, src, a, delta, nshape, C, unit_level)
    X = np.asarray(ZG.xblocks(v)[..., cols], dtype=np.float32)
    fpa, fcap = PX.fpix('0.003')
    Y = PX.resp_pix(X, fpa[:, cols], fcap[:, cols])
    G = dY + np.diff(Y - SF.resp(SF.TH_M2, X), axis=1)
    Zr = Y[:, 0]
    del Y, X
    beta = ZG.reset_rows(v, len(Zr))
    if beta is not None:
        Zr = Zr - beta[:, :, None]
    o = om[..., cols]
    rate = o[0][None]*Zr/a + (o[1:][None]*np.where(o[1:][None] > 0, G, 0)).sum(1)
    flux = z['flux|grow'].astype(float)
    flux[:, cols] = rate.sum(1)
    np.savez(P.OUT/v/f'{tag}_scheme.npz', flux=flux.astype(np.float32), var=z['var|grow'], cols=cols,
             om=om.astype(np.float32), a=a, delta=delta, nshape=nshape, reset=beta is not None)
    return om, flux


def quick(v, tags=('zcal',)):
    """depths from ratio light curves: new step (version 2), version 3, and the calibrated variants"""
    import flag_pipeline_fit as P
    import flag_pipeline_levels as LV
    D = P.load(v)
    bc = D['bc']
    F = {'version 2 (new step)': D['F']['grow'], 'version 3': D['F']['zero']}
    for t in tags:
        F[t] = LV.boxes(np.load(P.OUT/v/f'{t}_scheme.npz')['flux'], bc, D['drop'], D['patch'])
    names = list(F)
    dep, err, own, D, S = ZG.depths(v, F, names)
    wl, good = D['wlb'], D['good']
    aff = good & D['aff']
    e = 0.5*(S['box'][:, 1] + S['box'][:, 2])
    out = [f'{v}: depths from ratio light curves; {aff.sum()} touched boxes']
    if v.startswith('wasp39'):
        sl_, offs, so = ZG.soss_scores(v, wl, good, aff, dep, e, names, bc, width=28)
        out += sl_
        out.append(f'  {"variant":28s} 0.04 um (noise) chi2   0.2 um (noise) chi2')
        for k in names:
            out.append(f'  {k:28s} ' + ZG.fmt_score(ZG.noise_score(wl, dep[k], own[k])))
    ref = 'version 2 (new step)'
    out.append(f'  depth - version 2, touched boxes: mean +- error (chi2/n), median own error')
    for k in names:
        d = dep[k] - dep[ref]
        m = aff & np.isfinite(d) & (err[k] > 0)
        if k == ref or m.sum() == 0:
            out.append(f'  {k:28s} median own error {np.nanmedian(own[k][aff]):5.0f}')
            continue
        w = 1/err[k][m]**2
        mu_ = (w*d[m]).sum()/w.sum()
        out.append(f'  {k:28s} {mu_:+6.1f} +- {1/np.sqrt(w.sum()):4.1f} ({(w*(d[m] - mu_)**2).sum():5.1f}/{m.sum()})'
                   f'  median own error {np.nanmedian(own[k][aff]):5.0f}')
    txt = '\n'.join(out)
    print(txt)
    return dep, err, own, wl, aff, txt


# ------------------------------------------------------------------------------- version 4 as a full pipeline step
GUARD = 0.35        # a zero group that misses its first group difference by more than 35 % + 100 DN is not light


def zero_guard(Xmed, a):
    """(R, C) pixels whose zero group is not light, from the median ramp: |Z/a - G1| > GUARD G1 + 100 DN after the
    pixel's own response (lit pixels: Z/(a G1) 0.83-1.27 at the 99.9 % range; TRAPPIST-1's row 14, column 125 is 2.9)"""
    fpa, fcap = PX.fpix('0.003')
    Y = PX.resp_pix(Xmed[None], fpa, fcap)[0]
    Zl, G1 = Y[0]/a, Y[1] - Y[0]
    return np.abs(Zl - G1) > GUARD*np.abs(G1) + 100.0


def reset_blocks(X, Xmed, bad, half=5):
    """(nb, 24) the rows' reset level per block from the faint columns of the blocks themselves (as reset_level: the
    zero group minus its light, estimated from the light after it), with the +-half-block running mean and the visit
    median taken out, as zero_group_model.reset_rows; for visits without sci_reset_level.py's products"""
    nb, ng = X.shape[:2]
    K = ng - 1
    light = Xmed[K] - Xmed[0]
    faint = (light.max(0) < FAINT_MAX) & ~bad.any(0)
    faint[:8] = faint[504:] = False
    faint[FL.HOT] = False
    if faint.sum() < 16:
        return None
    out = np.empty((nb, X.shape[2]))
    for i in range(0, nb, 64):
        X0 = np.asarray(X[i:i + 64, 0], dtype=float)[..., faint]
        XK = np.asarray(X[i:i + 64, K], dtype=float)[..., faint]
        out[i:i + len(X0)] = np.median(X0 - (XK - X0)/K, axis=2)
    out -= np.median(out, 0)[None]
    sm = np.array([out[max(i - half, 0):i + half + 1].mean(0) for i in range(nb)])
    return sm - np.median(sm, 0)[None]


def full_step(v, chunk=32, extra_bad=None, tag='zcal'):
    """version 4 over every column: each pixel's rate from its zero group and group differences with the calibrated
    weights (cal_weights, target_fit), the zero group guard, the rows' reset level (sci_reset_level.py where measured,
    else the blocks' own faint columns), flows with validity from the median ramp, f_p everywhere. Writes
    zcal_scheme.npz with every column (cols 0-511) and drops the earlier zcal fits from spec_fits.npz"""
    import flag_pipeline_fit as P
    t0 = time.time()
    z = np.load(P.OUT/v/'extract.npz')
    Xmed = z['Xmed'].astype(float)
    bad = z['bad']
    if extra_bad is not None:                                   # test: further pixels replaced by their row neighbours
        Xmed = TB.fix(Xmed, extra_bad[None])
    M, fl, _ = FPL.masks(Xmed)
    flag, src = M['grow'], fl.any(0)
    a = ZG.zero_ratio(Xmed)
    delta, nshape, _ = target_info(v)
    C = curves(target_fit(v))
    om = cal_weights(Xmed, flag, src, a, delta, nshape, C)
    guard = zero_guard(Xmed, a)
    om[0][guard] = 0.0                                          # guarded pixels: the unit's group differences only
    sw = om.sum(0)
    om = np.where(sw > 0, om/np.where(sw > 0, sw, 1), om)
    okm = S2.valid_groups(Xmed)
    fpa, fcap = PX.fpix('0.003')
    X = ZG.xblocks(v)
    nb = len(X)
    beta = ZG.reset_rows(v, nb)
    src_beta = 'sci_reset_level.py'
    if beta is None:
        beta = reset_blocks(X, Xmed, bad)
        src_beta = 'faint columns of the blocks'
    if beta is None:
        beta = np.zeros((nb, Xmed.shape[1]))
        src_beta = 'none (too few faint columns)'
    flux = np.zeros((nb, 512))
    rates = None
    if os.environ.get('SAVE_RATES'):                            # per-pixel rates (nb, rows, 512) for row-weighted extraction
        rates = np.lib.format.open_memmap(P.OUT/v/f'{tag}_rates.npy', mode='w+', dtype=np.float32,
                                          shape=(nb,) + Xmed.shape[1:])
    for i in range(0, nb, chunk):
        Xc = np.asarray(X[i:i + chunk], dtype=np.float32)
        if extra_bad is not None:
            Xc = TB.fix(Xc, extra_bad[None, None]).astype(np.float32)
        Y = PX.resp_pix(Xc, fpa, fcap)
        G = np.diff(Y, axis=1)
        for b in range(len(Xc)):
            G[b] -= S2.redistribution(Xc[b].astype(float), okm).astype(np.float32)
        Zr = (Y[:, 0] - beta[i:i + chunk, :, None])/a
        rate = om[0][None]*Zr + (om[1:][None]*np.where(om[1:][None] > 0, G, 0)).sum(1)
        flux[i:i + len(Xc)] = rate.sum(1)
        if rates is not None:
            rates[i:i + len(Xc)] = rate
        del Xc, Y, G, Zr, rate
        if (i//chunk) % 8 == 0:
            print(f'  {v}: {min(i + chunk, nb)}/{nb} blocks, {time.time() - t0:.0f} s', flush=True)
    if rates is not None:
        rates.flush()
        del rates
    np.savez(P.OUT/v/f'{tag}_scheme.npz', flux=flux.astype(np.float32), var=z['var|grow'], cols=np.arange(512),
             om=om.astype(np.float32), a=a, delta=delta, nshape=nshape, reset=True, reset_source=src_beta,
             guard=guard, full=True)
    f = P.OUT/v/'spec_fits.npz'
    if f.exists() and tag == 'zcal':
        fits = dict(np.load(f, allow_pickle=True)['fits'].item())
        stale = [k for k in fits if k.startswith('zcal|')]
        if stale:
            np.savez(f, fits=np.array({k: x for k, x in fits.items() if not k.startswith('zcal|')}, dtype=object))
    wz = (om[0]*Xmed[0].clip(0)).sum(0)/np.maximum(Xmed[0].clip(0).sum(0), 1)
    print(f'{v}: version 4 over every column, {nb} blocks, {time.time() - t0:.0f} s; a = {a:.4f}; reset level from '
          f'{src_beta}; {guard.sum()} guarded zero groups at {[(int(r) + 4, int(c)) for r, c in zip(*np.where(guard))][:8]}; '
          f'light-weighted zero-group weight per column: median {np.median(wz[16:500]):.2f}, max {wz.max():.2f}', flush=True)


def decompose(v, chunk=32):
    """the full step's ingredients separately, per column and block (every row summed), for depth differences
    between them: Z the zero group read (f_p, reset level, / a); G (K reads) each group difference (f_p, flows,
    flags ignored); B version 2's rule with f_p (mean of the unflagged group differences, grow 5x3); C version 4's
    weights on the group differences only (renormalised per pixel); V4 the full step (as full_step). The current step
    (box) is extract.npz's flux|box: the shared curve M2 instead of f_p, uniform weights, box flags"""
    import flag_pipeline_fit as P
    t0 = time.time()
    z = np.load(P.OUT/v/'extract.npz')
    Xmed = z['Xmed'].astype(float)
    bad = z['bad']
    M, fl, _ = FPL.masks(Xmed)
    flag, src = M['grow'], fl.any(0)
    zs = np.load(P.OUT/v/'zcal_scheme.npz')
    om = zs['om'].astype(float)
    a = float(zs['a'])
    gw = om[1:].sum(0)
    omg = np.where(gw > 0, om[1:]/np.where(gw > 0, gw, 1), 0.0)
    okm = S2.valid_groups(Xmed)
    fpa, fcap = PX.fpix('0.003')
    X = ZG.xblocks(v)
    nb, ng = X.shape[:2]
    K = ng - 1
    beta = ZG.reset_rows(v, nb)
    if beta is None:
        beta = reset_blocks(X, Xmed, bad)
    if beta is None:
        beta = np.zeros((nb, Xmed.shape[1]))
    out = {k: np.zeros((nb, 512)) for k in ('Z', 'B', 'C', 'V4')}
    out['G'] = np.zeros((nb, K, 512))
    for i in range(0, nb, chunk):
        Xc = np.asarray(X[i:i + chunk], dtype=np.float32)
        Y = PX.resp_pix(Xc, fpa, fcap)
        G = np.diff(Y, axis=1)
        for b in range(len(Xc)):
            G[b] -= S2.redistribution(Xc[b].astype(float), okm).astype(np.float32)
        Zr = (Y[:, 0] - beta[i:i + chunk, :, None])/a
        sl = slice(i, i + len(Xc))
        out['Z'][sl] = Zr.sum(1)
        out['G'][sl] = G.sum(2)
        out['B'][sl] = FPL.rates(G, flag).sum(1)
        Gm = np.where(om[1:][None] > 0, G, 0)
        out['C'][sl] = (omg[None]*Gm).sum((1, 2))
        out['V4'][sl] = (om[0][None]*Zr + (om[1:][None]*Gm).sum(1)).sum(1)
        del Xc, Y, G, Zr, Gm
        if (i//chunk) % 8 == 0:
            print(f'  {v}: {min(i + chunk, nb)}/{nb} blocks, {time.time() - t0:.0f} s', flush=True)
    chk = np.abs(out['V4'] - zs['flux']).max(0)/np.maximum(np.abs(np.median(zs['flux'], 0)), 1)
    np.savez(OUT/f'decomp_{v}.npz', **{k: x.astype(np.float32) for k, x in out.items()}, K=K)
    print(f'{v}: ingredients saved, {time.time() - t0:.0f} s; V4 against the full step: max relative difference '
          f'{np.nanmax(chk[16:500]):.1e}', flush=True)


def decompose_report(v):
    """depth differences between the ingredients, per bin, from ratio light curves (shared noise cancels): f_p
    (B / box), the weights on the group differences (C / B), the zero group (V4 / C), all (V4 / box); and each read's
    depth against the mean group difference (Z / Gbar, G_k / Gbar)"""
    import flag_pipeline_fit as P
    D = P.load(v)
    A, sel = P.ratio_design(v, D)
    q = np.load(OUT/f'decomp_{v}.npz')
    K = int(q['K'])
    bc, drop, patch = D['bc'], D['drop'], D['patch']
    keep = ~drop[bc]
    nk = np.maximum(keep.sum(1), 1)
    cols = np.unique(bc.ravel())

    def binned(fc):
        fc = fc.astype(float).copy()
        med = np.median(fc, 0)
        for c in np.where(patch.any(0))[0]:
            nbr = [c_ for c_ in cols if 0 < abs(c_ - c) <= 3 and not drop[c_]]
            ref = np.median(fc[:, nbr]/med[nbr][None], 1)*med[c]
            fc[patch[:, c], c] = ref[patch[:, c]]
        return (fc[:, bc]*keep[None]).sum(-1)*3/nk[None]

    F = {k: binned(q[k]) for k in ('Z', 'B', 'C', 'V4')}
    F['box'] = D['F']['box']
    F['grow'] = D['F']['grow']
    for k in range(K):
        F[f'G{k + 1}'] = binned(q['G'][:, k])
    F['Gbar'] = sum(F[f'G{k + 1}'] for k in range(K))/K
    pairs = [('grow', 'box', 'flags: grow 5x3 instead of box (version 2)'),
             ('B', 'grow', 'response: own f_p instead of the shared curve'),
             ('B', 'box', 'flags and response together'),
             ('C', 'B', 'weights on the group differences'),
             ('V4', 'C', 'zero group added'), ('V4', 'B', 'zero group and weights together'),
             ('V4', 'box', 'all (version 4 - current step)')] + \
            [('Z', 'Gbar', 'zero group alone - mean group difference')] + \
            [(f'G{k + 1}', 'Gbar', f'group difference {k + 1} - mean') for k in range(K)]
    good, aff = D['good'], D['good'] & D['aff']
    un = good & ~D['aff']
    nbn = len(D['wlb'])
    res = {}
    for num, den, _ in pairs:
        r = np.full((nbn, 2), np.nan)
        for j in np.where(good)[0]:
            d, e, bt, _ = P.ratio_depth(F[num][sel, j]/F[den][sel, j], A)
            r[j] = d, e*bt
        res[f'{num}/{den}'] = r
    T = P.target(v)
    W = np.load(P.OUT/v/'white_mcmc.npz')
    depth = json.loads(str(W['par'])).get('rp', np.nan)**2*1e6
    lev = np.median(F['box'][:, :], 0)
    o = np.argsort(lev[un])
    thirds = [np.where(un)[0][o[:len(o)//3]], np.where(un)[0][o[len(o)//3:2*len(o)//3]],
              np.where(un)[0][o[2*len(o)//3:]], np.where(aff)[0]]
    out = [f'{v}: depth differences from ratio light curves (ppm; error-weighted mean +- its error from the bins\' own '
           f'errors; scatter / sqrt(n) in brackets); white depth {depth:.0f} ppm',
           f'  {"":46s} {"faint third":>22s} {"middle third":>22s} {"bright third":>22s} {"touched by flags":>22s}']
    out.append(f'  {"bin light (DN per group)":46s} ' + ' '.join(f'{np.median(lev[ix]):22.0f}' for ix in thirds))
    for num, den, lab in pairs:
        r = res[f'{num}/{den}']
        cells = []
        for ix in thirds:
            d, e = r[ix, 0], r[ix, 1]
            ok = np.isfinite(d) & (e > 0)
            w = 1/e[ok]**2
            m = (d[ok]*w).sum()/w.sum()
            cells.append(f'{m:+7.1f} +-{1/np.sqrt(w.sum()):5.1f} ({np.std(d[ok])/np.sqrt(ok.sum()):4.1f})')
        out.append(f'  {lab:46s} ' + ' '.join(f'{c:>22s}' for c in cells))
    txt = '\n'.join(out)
    print(txt)
    (OUT/f'decomp_{v}.txt').write_text(txt + '\n')
    np.savez(OUT/f'decomp_res_{v}.npz', wl=D['wlb'], good=good, aff=aff, lev=lev,
             **{k.replace('/', '_over_'): x for k, x in res.items()})
    return res


def offset_error(v, D=None):
    """per bin, the depth error the zero group's offset term adds to version 4 (ppm), which no light-curve residual
    shows: each pixel's zero group carries an offset with spread sb and mean mb (DN per pixel, the calibration's fit),
    so the bin's depth moves by delta * sum_pix w0 offset / F_bin, F_bin the bin's rate (DN per group). Returns the
    spread (sqrt of sum (w0 sb)^2) and the shift of the mean (sum w0 mb), both in ppm"""
    import flag_pipeline_fit as P
    D = D or P.load(v)
    zs = np.load(P.OUT/v/'zcal_scheme.npz')
    w0 = zs['om'][0].astype(float)                                          # (24, 512)
    delta = float(zs['delta'])
    C = curves(target_fit(v))
    bc, keep = D['bc'], ~D['drop'][D['bc']]
    nk = np.maximum(keep.sum(1), 1)
    s2 = ((w0**2).sum(0)[bc]*keep).sum(1)*(3/nk)**2
    s1 = (w0.sum(0)[bc]*keep).sum(1)*3/nk
    F = np.median(D['F']['zcal'], 0)
    return delta*np.sqrt(s2)*C['sb']/F*1e6, -delta*s1*C['mb']/F*1e6


LABEL = {'box': 'current step (box flags)', 'grow': 'version 2 (per-pixel flags, grow 5x3)',
         'zero': 'version 3 (zero group, leftover weights)', 'zcal': 'version 4 (weights measured on transits)'}


def emcee_spectra(v):
    """emcee depths per box of every scheme (zero / zcal inside their columns, the pipeline elsewhere)"""
    import flag_pipeline_fit as P
    import flag_pipeline_plots as FP
    D = P.load(v)
    fits = FP.fits_table(v)
    S = FP.spectra(v, D, fits)
    nb = len(D['wlb'])
    for sc in ('zero', 'zcal'):
        zs = np.load(P.OUT/v/f'{sc}_scheme.npz')
        inside = D['good'] & np.isin(D['bc'], zs['cols']).all(1)
        dz = np.full((nb, 3), np.nan)
        for j in range(nb):
            k = f'{sc}|{j}' if inside[j] else (f'grow|{j}' if D['aff'][j] else f'box|{j}')
            if k in fits:
                dz[j] = fits[k]['depth']
        S[sc] = dz
    e = {k: 0.5*(x[:, 1] + x[:, 2]) for k, x in S.items()}
    return D, S, e, inside


def compare_emcee(v):
    """emcee depths: version 2, 3 and 4 (calibrated weights); against SOSS for WASP-39"""
    D, S, e, inside = emcee_spectra(v)
    wl, good, bc = D['wlb'], D['good'], D['bc']
    aff = good & D['aff']
    un = inside & ~aff
    out = [f'{v}: emcee depths; {aff.sum()} touched boxes, {un.sum()} untouched boxes inside the saved columns']
    for sc in ('zero', 'zcal'):
        d = S[sc][:, 0] - S['grow'][:, 0]
        out.append(f'  {LABEL[sc]:44s} - version 2: touched mean {np.nanmean(d[aff]):+5.0f} (rms {np.nanstd(d[aff]):3.0f}), '
                   f'untouched inside {np.nanmean(d[un]):+5.0f} (rms {np.nanstd(d[un]):3.0f}); error / version 2: touched '
                   f'{np.nanmedian(e[sc][aff]/e["grow"][aff]):.3f}, untouched inside {np.nanmedian(e[sc][un]/e["grow"][un]):.3f}')
    if v.startswith('wasp39'):
        out.append('  against SOSS, 0.86-2.06 um: 0.04 um std (noise) chi2 | 0.2 um std (noise) chi2 | chi2 at 0.04 / '
                   '0.1 / 0.1 / 0.2 / 0.2 um (two phases) | r with November\'s factor')
        for sc in ('grow', 'zero', 'zcal'):
            ns = ZG.noise_score(wl, S[sc][:, 0], e[sc])
            cs = ZG.chi_scales(wl, S[sc][:, 0], e[sc])
            rk = ZG.soss_scores(v, wl, good, aff, {sc: S[sc][:, 0]}, e[sc], [sc], bc)[0][1].split()[-1]
            out.append(f'  {LABEL[sc]:44s} {ns[0][0]:4.0f} ({ns[0][1]:3.0f}) {ns[0][2]:4.1f} | {ns[1][0]:4.0f} '
                       f'({ns[1][1]:3.0f}) {ns[1][2]:4.1f} | ' + ' '.join(f'{c:4.1f}' for c, _ in cs) + f' | {rk}')
    txt = '\n'.join(out)
    print(txt)
    (OUT/f'compare_{v}.txt').write_text(txt + '\n')
    return D, S, e, inside


def full_compare(v):
    """the full step: emcee depths of every bin, version 4 against the current step (box flags) and version 2; errors;
    residual rms per bin; SOSS scores for WASP-39"""
    import flag_pipeline_fit as P
    import flag_pipeline_plots as FP
    D = P.load(v)
    fits = FP.fits_table(v)
    S = FP.spectra(v, D, fits)
    nb = len(D['wlb'])
    good, aff = D['good'], D['good'] & D['aff']
    dz = np.full((nb, 3), np.nan)
    res = {}
    for j in np.where(good)[0]:
        if f'zcal|{j}' in fits:
            dz[j] = fits[f'zcal|{j}']['depth']
    S['zcal'] = dz
    e = {k: 0.5*(x[:, 1] + x[:, 2]) for k, x in S.items()}
    for sc in ('box', 'grow', 'zcal'):
        r = np.full(nb, np.nan)
        for j in np.where(good)[0]:
            k = f'{sc}|{j}' if (sc != 'grow' or D['aff'][j]) else f'box|{j}'
            if k in fits:
                r[j] = np.nanstd(fits[k]['res'])*1e6
        res[sc] = r
    wl = D['wlb']
    un = good & ~D['aff']
    out = [f'{v}: version 4 over every bin ({np.isfinite(dz[:, 0]).sum()} of {good.sum()} bins fitted); {aff.sum()} '
           f'touched by the flags']
    for ref in ('box', 'grow'):
        d = S['zcal'][:, 0] - S[ref][:, 0]
        out.append(f'  version 4 - {LABEL[ref]:40s}: touched mean {np.nanmean(d[aff]):+5.0f} (rms {np.nanstd(d[aff]):3.0f}); '
                   f'untouched mean {np.nanmean(d[un]):+5.0f} (rms {np.nanstd(d[un]):3.0f}) ppm; errors / it: touched '
                   f'{np.nanmedian(e["zcal"][aff]/e[ref][aff]):.3f}, untouched {np.nanmedian(e["zcal"][un]/e[ref][un]):.3f}; '
                   f'residual rms / it: touched {np.nanmedian(res["zcal"][aff]/res[ref][aff]):.3f}, untouched '
                   f'{np.nanmedian(res["zcal"][un]/res[ref][un]):.3f}')
    if v.startswith('wasp39'):
        out.append('  against SOSS, 0.86-2.06 um: 0.04 um std (noise) chi2 | 0.2 um std (noise) chi2 | chi2 at 0.04 / '
                   '0.1 / 0.1 / 0.2 / 0.2 um | r with November\'s factor')
        for sc in ('box', 'grow', 'zcal'):
            ns = ZG.noise_score(wl, S[sc][:, 0], e[sc])
            cs = ZG.chi_scales(wl, S[sc][:, 0], e[sc])
            rk = ZG.soss_scores(v, wl, good, aff, {sc: S[sc][:, 0]}, e[sc], [sc], D['bc'])[0][1].split()[-1]
            out.append(f'  {LABEL[sc]:44s} {ns[0][0]:4.0f} ({ns[0][1]:3.0f}) {ns[0][2]:4.1f} | {ns[1][0]:4.0f} '
                       f'({ns[1][1]:3.0f}) {ns[1][2]:4.1f} | ' + ' '.join(f'{c:4.1f}' for c, _ in cs) + f' | {rk}')
    txt = '\n'.join(out)
    print(txt)
    (OUT/f'full_{v}.txt').write_text(txt + '\n')
    np.savez(OUT/f'full_{v}.npz', wl=wl, good=good, aff=aff, **{f'depth|{k}': x for k, x in S.items()},
             **{f'res|{k}': x for k, x in res.items()})
    return D, S, e, res


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'pool':
        pool()
    elif stage == 'measure':
        cal, vf = pool(verbose=False)
        for v in (cal if sys.argv[2] == 'all' else sys.argv[2:]):
            if v == 'all' or (OUT/f'{v}.npz').exists() and sys.argv[2] == 'all':
                continue
            measure(v, vf)
    elif stage == 'fit':
        cal = pool(verbose=False)[0]
        sets = {'t1': ('fit_t1', {v for v in cal if v.startswith('trappist1')}),
                'others': ('fit_others', {v for v in cal if not v.startswith('trappist1')}), 'all': ('fit', set(cal))}
        for k in (sys.argv[2:] or ['t1', 'others']):
            fit(sets[k][1], tag=sets[k][0])
    elif stage == 'full':
        for v in sys.argv[2:]:
            full_step(v)
    elif stage == 'full_compare':
        for v in sys.argv[2:]:
            full_compare(v)
    elif stage == 'decompose':
        for v in sys.argv[2:]:
            decompose(v)
            decompose_report(v)
    elif stage == 'decompose_report':
        for v in sys.argv[2:]:
            decompose_report(v)
    elif stage == 'compare':
        for v in sys.argv[2:]:
            compare_emcee(v)
    elif stage == 'apply':
        for v in sys.argv[2:]:
            scheme_cal(v, 'zcal', curves(target_fit(v)))
            quick(v)
