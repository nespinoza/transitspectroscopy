"""Light curves of flag_pipeline.py: white light, transit spectra of both flag steps, residuals per wavelength.

Model: transit (batman, quadratic limb darkening in Kipping's q1, q2, the block's 27 s exposure supersampled) times a
systematics curve S(t) = c0 (1 + c1 x + c2 x^2 + A exp(-t/tau) + regressors), x = scaled time. Least squares first,
then emcee started from a ball around the least-squares solution (half its 1-sigma errors) with free white-noise
jitter.

White light (stage 'white'): the 3-column boxes the flag step leaves untouched (identical in both pipelines), so the
orbit and the systematics shape are common to both spectra. The systematics form is chosen from the residuals of a set
of least-squares fits (BIC, time-averaged rms, correlation with the trace position), written to white_models.txt.
Spectra (stage 'spec'): every box; the boxes the flag step touches are fitted once per pipeline. t0, a/R*, b and tau
are fixed at the white-light values; rp, q1, q2, c0, c1 (c2), A and the jitter are free per box.
Differences (stage 'diff'): depth(new) - depth(current) per touched box from the ratio of the two light curves (shared
noise cancels), regressed on the white-light transit shape.

  python prism_multi/flag_pipeline_fit.py white <visit>
  python prism_multi/flag_pipeline_fit.py spec <visit>
  python prism_multi/flag_pipeline_fit.py spec_zero <visit>     boxes of the zero-group scheme (zero_group_model.py)
  python prism_multi/flag_pipeline_fit.py diff <visit>
Products in runs/prism_multi/pipeline/<visit>/.
"""
import os

for v_ in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[v_] = '1'

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import batman  # noqa: E402
import celerite2  # noqa: E402
from celerite2 import terms  # noqa: E402
import emcee  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import median_filter  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

OUT = Path('runs/prism_multi/pipeline')
SCHEMES = ('box', 'grow')
TARGETS = {
    'trappist1': dict(name='TRAPPIST-1 e', per=6.101013, orbit='free'),
    'trappist1 h': dict(name='TRAPPIST-1 h', per=18.772866, orbit='free'),
    # orbit of Carter et al. (2024), as in wasp39_juliet.py, so the spectra compare with the literature
    'wasp39': dict(name='WASP-39 b', per=4.0552842, orbit='fixed', a=11.390, inc=87.7369),
}
BOUNDS = dict(t0=(-np.inf, np.inf), rp=(0.01, 0.35), a=(3.0, 150.0), b=(0.0, 1.0), q1=(0.0, 1.0), q2=(0.0, 1.0),
              c0=(0.5, 1.5), c1=(-0.5, 0.5), c2=(-0.5, 0.5), A=(-0.05, 0.05), tau=(0.01, 2.0), logs=(-14.0, -2.0),
              dy=(-1.0, 1.0), dx=(-1.0, 1.0), k=(-5.0, 5.0),
              logsg=(-14.0, -3.0), logrho=(np.log(0.02), np.log(4.0)))     # GP amplitude, timescale (hours)
SS = 5                                                      # supersampling of the transit over a block


def target(v):
    if v.startswith('trappist1_01981o053'):                      # GO 1981 observation 53: TRAPPIST-1 h
        return TARGETS['trappist1 h']
    return TARGETS['trappist1' if v.startswith('trappist1') else 'wasp39']


def config(v):
    f = OUT/v/'config.json'
    return json.load(open(f)) if f.exists() else {}


def column_screen(v, z, bc):
    """Detector artifacts in single columns, found against each column's neighbours (identical for both pipelines):
    noisy columns (block-to-block scatter of the ratio to the neighbours > 2x theirs) and diluted ones (transit in
    the ratio beyond 6 sigma and 15 % of the depth) are dropped from their bin; short events (a 9-block running
    median beyond 6 sigma, e.g. a cosmic-ray hit with persistence) are replaced by the neighbours' light curve.
    Computed on the current step's column fluxes, cached in screen.npz."""
    f = OUT/v/'screen.npz'
    if f.exists():
        q = np.load(f)
        return q['drop'], q['patch']
    F = z['flux|box'].astype(float)
    t = z['t']
    nb = len(t)
    cols = np.unique(bc.ravel())
    med = np.median(F, 0)
    fn = F/np.where(med != 0, med, 1)[None]
    white = F[:, cols].sum(1)
    t0, rp, dur = first_guess(dict(t=t), white/np.median(white))
    intr = (np.abs(t - t0) < 0.35*dur).astype(float)
    x = (t - t.mean())/(t.max() - t.min())
    A = np.stack([np.ones(nb), x, x**2, intr], -1)
    sig, q_all = {}, {}
    for c in cols:
        nbr = [c_ for c_ in cols if 0 < abs(c_ - c) <= 3]
        q = fn[:, c]/np.median(fn[:, nbr], 1) - 1
        q_all[c] = q
        sig[c] = 1.4826*np.median(np.abs(np.diff(q)))/np.sqrt(2)
    drop = np.zeros(512, bool)
    patch = np.zeros((nb, 512), bool)
    lines = []
    # the saturated region is what the flag step is tested on: columns within 4 of a flagged pixel are left alone
    fcol = np.where(z['fl'].any((0, 1)))[0]
    sat = np.zeros(512, bool)
    for c in fcol:
        sat[max(c - 4, 0):c + 5] = True
    # detector columns found diluted in WASP-39 (brightest trace, same detector rows) are dropped in every visit
    w39 = OUT/'wasp39'/'screen.npz'
    if v != 'wasp39' and w39.exists():
        known = np.load(w39)['drop'] & ~sat
        drop |= known
        lines += [f'  column {c}: dropped (found diluted in WASP-39)' for c in np.where(known)[0]]
    for c in cols:
        if sat[c] or drop[c]:
            continue
        nbr = [c_ for c_ in cols if 0 < abs(c_ - c) <= 3]
        q = q_all[c]
        p, *_ = np.linalg.lstsq(A, q, rcond=None)
        e = q - A @ p
        sd = np.sqrt(np.linalg.inv(A.T @ A)[3, 3]*(e**2).mean())
        noisy = sig[c] > 2.0*np.median([sig[c_] for c_ in nbr])
        diluted = abs(p[3]) > 6*sd and abs(p[3]) > 0.15*rp**2
        s9 = median_filter(e, 9, mode='nearest')
        ev = np.abs(s9) > 6*1.25*sig[c]/3
        if ev.any():
            ev = np.convolve(ev, np.ones(13), 'same') > 0
        if noisy or diluted or ev.mean() > 0.15:
            drop[c] = True
            lines.append(f'  column {c}: dropped ({"noisy " if noisy else ""}{"diluted " if diluted else ""}'
                         f'{"long event " if ev.mean() > 0.15 else ""}; scatter {sig[c]*1e6:.0f} ppm vs neighbours '
                         f'{np.median([sig[c_] for c_ in nbr])*1e6:.0f}, transit in the ratio {p[3]*1e6:+.0f} +- {sd*1e6:.0f} ppm)')
        elif ev.any():
            patch[:, c] = ev
            lines.append(f'  column {c}: {ev.sum()} blocks replaced by the neighbours (event peak {np.abs(s9).max()*1e6:.0f} ppm)')
    txt = f'{v}: column screen, {drop.sum()} columns dropped, {patch.any(0).sum()} patched\n' + '\n'.join(lines)
    print(txt, flush=True)
    (OUT/v/'screen.txt').write_text(txt + '\n')
    np.savez(f, drop=drop, patch=patch)
    return drop, patch


def load(v):
    """box light curves of both pipelines (screened columns), white light of the untouched boxes, regressors"""
    z = np.load(OUT/v/'extract.npz')
    t, bc, wl = z['t'], z['bc'], z['wl']
    drop, patch = column_screen(v, z, bc)
    F, E = {}, {}
    # the zero group in the rates (zero_group_model.py scheme) and with read weights calibrated on training transits
    # (read_weight_calib.py scheme_cal), if made
    extra = {s: np.load(OUT/v/f'{s}_scheme.npz') for s in ('zero', 'zcal', 'zopt') if (OUT/v/f'{s}_scheme.npz').exists()}
    for s in SCHEMES + tuple(extra):
        fc = (extra[s]['flux'] if s in extra else z[f'flux|{s}']).astype(float)
        cols = np.unique(bc.ravel())
        med = np.median(fc, 0)
        for c in np.where(patch.any(0))[0]:
            nbr = [c_ for c_ in cols if 0 < abs(c_ - c) <= 3 and not drop[c_]]
            ref = np.median(fc[:, nbr]/med[nbr][None], 1)*med[c]
            fc[patch[:, c], c] = ref[patch[:, c]]
        keep = ~drop[bc]                                              # (nbox, 3)
        nk = np.maximum(keep.sum(1), 1)
        F[s] = (fc[:, bc]*keep[None]).sum(-1)*3/nk[None]
        E[s] = np.sqrt(((extra[s]['var'] if s in extra else z[f'var|{s}'])[bc]*keep).sum(-1))*3/nk
    wlb = np.nanmean(wl[bc], 1)
    aff = np.any(F['box'] != F['grow'], axis=0)
    good = np.isfinite(wlb) & np.all(np.isfinite(F['box']), 0) & np.all(np.isfinite(F['grow']), 0) & (keep.sum(1) >= 2)
    white = F['box'][:, good & ~aff].sum(1)
    th = (t - t[0])*24.0
    reg = dict(dy=z['ycen'] - np.median(z['ycen']), dx=z['xshift'] - np.median(z['xshift']))
    texp = float(np.median(np.diff(t)))
    return dict(t=t, th=th, F=F, E=E, wlb=wlb, bc=bc, aff=aff, good=good, white=white, reg=reg, texp=texp,
                h=json.loads(str(z['header'])), nrej=z['nrej'], drop=drop, patch=patch)


def clip(res, k=5.0):
    """blocks within k robust sigma of the median residual"""
    r = res - np.median(res)
    mad = np.median(np.abs(r))
    return np.abs(r) < k*1.4826*mad if mad > 0 else np.ones(len(r), bool)


class Model:
    """transit x systematics for fixed times; p is a dict of every parameter (free and fixed)"""

    def __init__(self, t, th, texp, per, kind, reg=None, cm=None):
        self.t, self.th, self.kind = t, th, kind
        self.x = (th - th.mean())/(th.max() - th.min())
        self.reg = reg or {}
        self.cm = cm
        self.pr = batman.TransitParams()
        pr = self.pr
        pr.t0, pr.per, pr.rp, pr.a, pr.inc, pr.ecc, pr.w = t.mean(), per, 0.1, 10.0, 89.0, 0.0, 90.0
        pr.u, pr.limb_dark = [0.3, 0.2], 'quadratic'
        self.m = batman.TransitModel(pr, t, supersample_factor=SS, exp_time=texp)

    def transit(self, p):
        pr = self.pr
        pr.t0, pr.rp, pr.a = p['t0'], p['rp'], p['a']
        pr.inc = p['inc'] if 'inc' in p else np.degrees(np.arccos(p['b']/p['a']))
        sq = np.sqrt(p['q1'])
        pr.u = [2*sq*p['q2'], sq*(1 - 2*p['q2'])]
        return self.m.light_curve(pr)

    def sys(self, p):
        s = 1.0 + p.get('c1', 0.0)*self.x
        if 'quad' in self.kind:
            s = s + p['c2']*self.x**2
        if 'exp' in self.kind:
            s = s + p['A']*np.exp(-self.th/p['tau'])
        for k, r in self.reg.items():
            s = s + p[k]*r
        if self.cm is not None:
            s = s + p['k']*self.cm
        return p['c0']*s

    def __call__(self, p):
        return self.transit(p)*self.sys(p)


def sys_names(kind, reg, cm=False):
    n = ['c0']
    if 'lin' in kind or 'quad' in kind:
        n.append('c1')
    if 'quad' in kind:
        n.append('c2')
    if 'exp' in kind:
        n += ['A', 'tau']
    n += list(reg)
    if cm:
        n.append('k')
    return n


def pdict(names, x, fixed):
    p = dict(fixed)
    p.update(zip(names, x))
    return p


def lsq(y, M, names, x0, fixed):
    lo = np.array([BOUNDS[n][0] if n != 't0' else x0[names.index('t0')] - 0.03 for n in names])
    hi = np.array([BOUNDS[n][1] if n != 't0' else x0[names.index('t0')] + 0.03 for n in names])
    x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
    r = least_squares(lambda x: y - M(pdict(names, x, fixed)), x0, bounds=(lo, hi), x_scale='jac', max_nfev=4000)
    res = y - M(pdict(names, r.x, fixed))
    s2 = (res**2).sum()/(len(y) - len(names))
    try:
        cov = np.linalg.inv(r.jac.T @ r.jac)*s2
        err = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        err = np.full(len(names), np.nan)
    return r.x, err, res, lo, hi


def bic(res, k):
    n = len(res)
    return n*np.log((res**2).sum()/n) + k*np.log(n)


def binned_rms(res, sizes):
    out = []
    for m in sizes:
        nb = len(res)//m
        r = res[:nb*m].reshape(nb, m).mean(1)
        out.append(np.sqrt((r**2).mean())*np.sqrt(nb/(nb - 1)) if nb > 1 else np.nan)
    return np.array(out)


def beta(res, sizes):
    s1 = res.std()
    ex = np.array([s1/np.sqrt(m) for m in sizes])
    return float(np.nanmedian(binned_rms(res, sizes)/ex))


def gp_of(p, th):
    """Matern-3/2 GP (amplitude exp(logsg), timescale exp(logrho) hours) plus white jitter exp(logs)"""
    gp = celerite2.GaussianProcess(terms.Matern32Term(sigma=np.exp(p['logsg']), rho=np.exp(p['logrho'])), mean=0.0)
    gp.compute(th, diag=np.full(len(th), np.exp(2*p['logs'])), quiet=True)
    return gp


def log_prob(x, y, M, names, fixed, lo, hi):
    if np.any(x <= lo) or np.any(x >= hi):
        return -np.inf
    p = pdict(names, x, fixed)
    if 'b' in p and p['b'] >= 1.0 + p['rp']:
        return -np.inf
    r = y - M(p)
    if 'logsg' in p:
        ll = gp_of(p, M.th).log_likelihood(r)
        return ll if np.isfinite(ll) else -np.inf
    s2 = np.exp(2*p['logs'])
    return -0.5*((r**2).sum()/s2 + len(y)*np.log(2*np.pi*s2))


def noise_names(gp, fixed):
    return ['logs'] + (['logsg'] if gp else []) + (['logrho'] if gp and 'logrho' not in fixed else [])


def run_emcee(y, M, names, xls, els, fixed, lo, hi, nwalk, nburn, nprod, seed=0, gp=False):
    """emcee from a ball around the least-squares solution (half its 1-sigma errors); noise: white jitter, or a
    Matern-3/2 GP plus jitter (both amplitudes started at the residual rms / sqrt 2, timescale at 0.3 h)"""
    rng = np.random.default_rng(seed)
    nn = noise_names(gp, fixed)
    res = y - M(pdict(names, xls, fixed))
    st0 = {'logs': np.log(res.std()/(np.sqrt(2) if gp else 1)), 'logsg': np.log(res.std()/np.sqrt(2)),
           'logrho': np.log(0.3)}
    x0 = np.r_[xls, [st0[n] for n in nn]]
    e0 = np.r_[np.where(np.isfinite(els) & (els > 0), els, 1e-4), [0.1]*len(nn)]
    names = names + nn
    lo = np.r_[lo, [BOUNDS[n][0] for n in nn]]
    hi = np.r_[hi, [BOUNDS[n][1] for n in nn]]
    ndim = len(names)
    nwalk = max(nwalk, 2*ndim + 2)
    nwalk += nwalk % 2
    p0 = x0 + 0.5*e0*rng.standard_normal((nwalk, ndim))
    p0 = np.clip(p0, lo + 1e-6*(hi - lo), hi - 1e-6*(hi - lo))
    s = emcee.EnsembleSampler(nwalk, ndim, log_prob, args=(y, M, names, fixed, lo, hi))
    st = s.run_mcmc(p0, nburn, progress=False)
    s.reset()
    s.run_mcmc(st, nprod, progress=False)
    ch = s.get_chain(flat=True, thin=5)
    tau = s.get_autocorr_time(tol=0)
    return names, ch, float(np.mean(s.acceptance_fraction)), tau, s.get_log_prob(flat=True, thin=5)


def gp_pred(p, M, r):
    """the GP's correlated component of the residuals r (latent mean at the data times)"""
    return gp_of(p, M.th).predict(r) if 'logsg' in p else np.zeros_like(r)


def summary(names, ch):
    q = np.percentile(ch, [16, 50, 84], axis=0)
    return {n: (float(q[1, i]), float(q[1, i] - q[0, i]), float(q[2, i] - q[1, i])) for i, n in enumerate(names)}


# ---------------------------------------------------------------------------------------------------- white light
def first_guess(D, y):
    t = D['t']
    s = median_filter(y, 9, mode='nearest')
    n = len(t)
    e = np.r_[0:int(0.15*n), int(0.85*n):n]
    s = s/np.polyval(np.polyfit(t[e], s[e], 1), t)
    depth = 1 - np.percentile(s, 2)
    idx = np.where(s < 1 - 0.5*depth)[0]
    runs = np.split(idx, np.where(np.diff(idx) > 3)[0] + 1)
    best = max(runs, key=len)
    return float(t[best].mean()), float(np.sqrt(max(depth, 1e-4))), float(t[best[-1]] - t[best[0]])


def transit_names(T, white=True):
    if not white:
        return ['rp', 'q1', 'q2']
    return ['t0', 'rp', 'a', 'b', 'q1', 'q2'] if T['orbit'] == 'free' else ['t0', 'rp', 'q1', 'q2']


def transit_fixed(T, white=True, wpar=None):
    f = {}
    if T['orbit'] == 'fixed':
        f.update(a=T['a'], inc=T['inc'])
    if not white:
        f.update({k: wpar[k] for k in ('t0', 'a', 'b', 'inc') if k in wpar})
    return f


def white_clip(D, T, y, sl):
    """blocks kept in the white light: 5 robust sigma about a least-squares transit x linear-trend fit"""
    t0g, rpg, durg = first_guess(dict(t=D['t'][sl]), y)
    ag = T['per']/(np.pi*durg)*np.sqrt((1 + rpg)**2 - 0.09) if T['orbit'] == 'free' else T['a']
    M = Model(D['t'][sl], D['th'][sl], D['texp'], T['per'], 'lin')
    names = transit_names(T) + ['c0', 'c1']
    g = dict(t0=t0g, rp=rpg, a=ag, b=0.3, q1=0.3, q2=0.3, c0=1.0, c1=0.0)
    _, _, res, _, _ = lsq(y, M, names, np.array([g[n] for n in names]), transit_fixed(T))
    return clip(res), (t0g, rpg, ag)


def white(v):
    D = load(v)
    T = target(v)
    y0 = D['white']/np.median(D['white'])
    t0g, rpg, durg = first_guess(D, y0)
    lines = [f'{v} white light ({T["name"]}): {len(y0)} blocks of {D["texp"]*86400:.1f} s, untouched boxes '
             f'{(D["good"] & ~D["aff"]).sum()} of {D["good"].sum()}; first guess t0 {t0g:.5f}, depth {rpg**2*1e6:.0f} ppm, '
             f'duration {durg*24:.2f} h']
    kinds = ['lin', 'quad', 'exp', 'explin', 'expquad']
    regs = {'none': [], 'trace y': ['dy']}
    sizes = [2, 4, 8, 16, 32, 64]
    rows, fits = [], {}
    for trim in (0, 3, 10, 25):
        sl = slice(trim, None)
        y = y0[sl]/np.median(y0[sl])
        m, (t0g, rpg, ag) = white_clip(D, T, y, sl)
        sel = np.arange(len(D['t']))[sl][m]
        y = y[m]
        lines.append(f'  first {trim} blocks dropped: {(~m).sum()} blocks clipped (5 sigma)')
        for kind in kinds:
            for rname, rk in regs.items():
                M = Model(D['t'][sel], D['th'][sel], D['texp'], T['per'], kind, {k: D['reg'][k][sel] for k in rk})
                names = transit_names(T) + sys_names(kind, rk)
                g = dict(t0=t0g, rp=rpg, a=ag, b=0.3, q1=0.3, q2=0.3, c0=1.0, c1=0.0, c2=0.0, A=1e-3, tau=0.3,
                         dy=0.0, dx=0.0)
                best = None
                for tau0 in ((0.05, 0.3, 1.0) if 'exp' in kind else (0.3,)):
                    for A0 in ((1e-3, -1e-3) if 'exp' in kind else (1e-3,)):
                        g.update(tau=tau0, A=A0)
                        r_ = lsq(y, M, names, np.array([g[n] for n in names]), transit_fixed(T))
                        if best is None or (r_[2]**2).sum() < (best[2]**2).sum():
                            best = r_
                x, e, res, lo, hi = best
                p = pdict(names, x, transit_fixed(T))
                r_pos = [np.corrcoef(res, D['reg'][k][sel])[0, 1] for k in ('dy', 'dx')]
                rows.append((trim, kind, rname, len(names), bic(res, len(names)), res.std()*1e6, beta(res, sizes),
                             r_pos, p['rp']**2*1e6, p.get('tau', np.nan), p.get('A', np.nan)))
                fits[(trim, kind, rname)] = (names, x, e, res)
    for trim in (0, 3, 10, 25):
        rr = [r for r in rows if r[0] == trim]
        bmin = min(r[4] for r in rr)
        lines.append(f'\n  first {trim} blocks dropped: model, regressors, k, dBIC, rms ppm, beta (time-averaged rms / '
                     f'white, 2-64 blocks), corr(res, trace y / x shift), depth ppm, tau h, A ppm')
        for r in sorted(rr, key=lambda r: r[4]):
            lines.append(f'    {r[1]:8s} {r[2]:8s} {r[3]:2d}  {r[4] - bmin:+7.1f}  {r[5]:6.1f}  {r[6]:.2f}  '
                         f'{r[7][0]:+.2f} {r[7][1]:+.2f}  {r[8]:7.0f}  {r[9]:6.3f}  {r[10]*1e6:+7.0f}')
    txt = '\n'.join(lines)
    print(txt, flush=True)
    (OUT/v/'white_models.txt').write_text(txt + '\n')
    np.savez(OUT/v/'white_models.npz', **{f'{k[0]}|{k[1]}|{k[2]}|{n}': a for k, val in fits.items()
                                          for n, a in zip(('names', 'x', 'e', 'res'), val)}, y0=y0)


def white_mcmc(v, noise=None, kind=None, tag=None):
    """emcee on the chosen white-light model (config.json: trim, kind, regressors, noise 'white' or 'gp'), on the
    blocks kept by the 5-sigma clip"""
    D = load(v)
    T = target(v)
    cfg = config(v)
    trim, rk = cfg['trim'], cfg.get('reg', [])
    kind = kind or cfg['kind']
    noise = noise or cfg.get('noise', 'white')
    sl = slice(trim, None)
    y0 = D['white']/np.median(D['white'])
    y = y0[sl]/np.median(y0[sl])
    m, _ = white_clip(D, T, y, sl)
    sel = np.arange(len(D['t']))[sl][m]
    y = y[m]
    M = Model(D['t'][sel], D['th'][sel], D['texp'], T['per'], kind, {k: D['reg'][k][sel] for k in rk})
    Z = np.load(OUT/v/'white_models.npz')
    key = f'{trim}|{kind}|none'                     # least-squares start: the same model without regressors
    names = [str(n) for n in Z[key + '|names']] + list(rk)
    x0 = np.r_[Z[key + '|x'], np.zeros(len(rk))]
    xls, els, _, lo, hi = lsq(y, M, names, x0, transit_fixed(T))
    t1 = time.time()
    nw, nburn, nprod = cfg.get('white_walk', 64), cfg.get('white_burn', 4000), cfg.get('white_prod', 8000)
    names2, ch, acc, tau, lp = run_emcee(y, M, names, xls, els, transit_fixed(T), lo, hi, nw, nburn, nprod, seed=1,
                                         gp=noise == 'gp')
    S = summary(names2, ch)
    med = {n: S[n][0] for n in names2}
    p = dict(transit_fixed(T))
    p.update(med)
    if 'b' in p:
        p['inc'] = float(np.degrees(np.arccos(p['b']/p['a'])))
    model = M(p)
    res = y - model
    g = gp_pred(p, M, res)
    lmax = float(lp.max())
    lines = [f'{v} white light emcee: {kind}, regressors {rk}, noise {noise}, first {trim} blocks dropped, {(~m).sum()} '
             f'clipped; {len(y)} blocks; {nw} walkers, {nburn} burn-in + {nprod} steps; {ch.shape[0]} samples, acceptance '
             f'{acc:.2f}, autocorrelation time (steps) max {tau.max():.0f} (production = {nprod/tau.max():.0f} tau); '
             f'{time.time() - t1:.0f} s']
    for n in names2:
        m_, lo_, hi_ = S[n]
        lines.append(f'  {n:6s} {m_:.7g}  -{lo_:.3g} +{hi_:.3g}')
    dep = ch[:, names2.index('rp')]**2*1e6
    lines.append(f'  depth {np.median(dep):.0f} -{np.median(dep) - np.percentile(dep, 16):.0f} '
                 f'+{np.percentile(dep, 84) - np.median(dep):.0f} ppm; residual rms {res.std()*1e6:.0f} ppm, '
                 f'beta {beta(res, [2, 4, 8, 16, 32, 64]):.2f}; after the GP component: rms {(res - g).std()*1e6:.0f} '
                 f'ppm, beta {beta(res - g, [2, 4, 8, 16, 32, 64]):.2f}; max log L {lmax:.1f}, '
                 f'BIC {-2*lmax + len(names2)*np.log(len(y)):.1f}')
    txt = '\n'.join(lines)
    print(txt, flush=True)
    tag = tag if tag is not None else ('' if (noise == cfg.get('noise', 'white') and kind == cfg['kind'])
                                       else f'_{kind}_{noise}')
    (OUT/v/f'white_mcmc{tag}.txt').write_text(txt + '\n')
    np.savez(OUT/v/f'white_mcmc{tag}.npz', names=np.array(names2), chain=ch.astype(np.float32), lp=lp, y=y,
             model=model, gp=g, t=D['t'][sel], sel=sel, trim=trim, par=json.dumps(p), tau=tau, acc=acc, noise=noise)


# ------------------------------------------------------------------------------------------------------- spectra
_G = {}


def _init(v):
    D = load(v)
    T = target(v)
    cfg = config(v)
    W = np.load(OUT/v/'white_mcmc.npz')
    wp = json.loads(str(W['par']))
    cm = None
    if cfg.get('common_mode'):          # the white light's correlated component (GP), else its residual
        cm = W['gp'] if np.any(W['gp'] != 0) else W['y']/W['model'] - 1
    _G.update(D=D, T=T, wp=wp, sel=W['sel'], kind=cfg['kind'], rk=cfg.get('reg', []), cm=cm, nw=cfg.get('nwalk', 32),
              nburn=cfg.get('nburn', 3000), nprod=cfg.get('nprod', 5000), noise=cfg.get('noise_spec', 'white'))


def fit_box(arg):
    """one bin: least squares, 5-sigma block clip, least squares again, emcee; arrays returned on the white-light
    blocks (NaN where clipped)"""
    s, j = arg
    D, T, wp, sel = _G['D'], _G['T'], _G['wp'], _G['sel']
    y = D['F'][s][sel, j]
    y = y/np.median(y)
    fixed = {k: wp[k] for k in ('t0', 'a', 'inc')}
    if 'exp' in _G['kind']:
        fixed['tau'] = wp['tau']
    gp = _G['noise'].startswith('gp')
    if _G['noise'] == 'gp':                                            # GP timescale of the white light
        fixed['logrho'] = wp['logrho']
    names = ['rp', 'q1', 'q2'] + [n for n in sys_names(_G['kind'], _G['rk'], _G['cm'] is not None) if n != 'tau']
    g = dict(rp=wp['rp'], q1=wp['q1'], q2=wp['q2'], c0=1.0, c1=0.0, c2=0.0, A=wp.get('A', 0.0), dy=0.0, dx=0.0, k=1.0)

    def model_on(k):
        return Model(D['t'][sel][k], D['th'][sel][k], D['texp'], T['per'], _G['kind'],
                     {r: D['reg'][r][sel][k] for r in _G['rk']}, None if _G['cm'] is None else _G['cm'][k])

    def best_ls(M, yy, start):
        best = None
        for rp0 in (start['rp'], 0.9*start['rp'], 1.1*start['rp']):
            st = dict(start, rp=rp0)
            r = lsq(yy, M, names, np.array([st[n] for n in names]), fixed)
            if best is None or (r[2]**2).sum() < (best[2]**2).sum():
                best = r
        return best

    allk = np.ones(len(y), bool)
    xls, els, res_ls, lo, hi = best_ls(model_on(allk), y, g)
    keep = clip(res_ls)
    M = model_on(keep)
    if not keep.all():
        xls, els, res_ls, lo, hi = best_ls(M, y[keep], dict(zip(names, xls)))
    t1 = time.time()
    names2, ch, acc, tau, _ = run_emcee(y[keep], M, names, xls, els, fixed, lo, hi, _G['nw'], _G['nburn'], _G['nprod'],
                                        seed=1000 + j, gp=gp)
    S = summary(names2, ch)
    p = dict(fixed)
    p.update({n: S[n][0] for n in names2})
    model = M(p)
    gpc = gp_pred(p, M, y[keep] - model)
    dep = ch[:, 0]**2*1e6
    q = np.percentile(dep, [16, 50, 84])

    def full(a):
        o = np.full(len(y), np.nan, np.float32)
        o[keep] = a
        return o
    return dict(s=s, j=j, names=names2, summ=S, depth=(float(q[1]), float(q[1] - q[0]), float(q[2] - q[1])),
                depth_ls=float(xls[0]**2*1e6), acc=acc, tau=float(np.max(tau)), nclip=int((~keep).sum()),
                res=full(y[keep]/model - 1), gp=full(gpc/model), model=full(model), y=y.astype(np.float32),
                dt=time.time() - t1, samples=dep[::max(len(dep)//2000, 1)].astype(np.float32))


def spec(v, scheme=None):
    """emcee fit of every box (current step), the touched boxes (new step); scheme 'zero': the boxes inside the columns
    of zero_scheme.npz (zero group in the rates)"""
    D = load(v)
    todo = [('box', j) for j in np.where(D['good'])[0]] + [('grow', j) for j in np.where(D['good'] & D['aff'])[0]]
    if scheme in ('zero', 'zcal', 'zopt'):
        inside = np.isin(D['bc'], np.load(OUT/v/f'{scheme}_scheme.npz')['cols']).all(1)
        todo = [(scheme, j) for j in np.where(D['good'] & inside)[0]]
    done = {}
    f = OUT/v/'spec_fits.npz'
    if f.exists():
        z = np.load(f, allow_pickle=True)
        done = dict(z['fits'].item())
    todo = [a for a in todo if f'{a[0]}|{a[1]}' not in done]
    print(f'{v}: {len(todo)} box fits to do ({len(done)} done)', flush=True)
    t1 = time.time()
    with Pool(int(os.environ.get('NPROC', 6)), initializer=_init, initargs=(v,)) as pool:
        for i, r in enumerate(pool.imap_unordered(fit_box, todo)):
            done[f'{r["s"]}|{r["j"]}'] = r
            if (i + 1) % 10 == 0 or i + 1 == len(todo):
                np.savez(f, fits=np.array(done, dtype=object))
                print(f'  {i + 1}/{len(todo)} fits, {time.time() - t1:.0f} s; last: {r["s"]} box {r["j"]} '
                      f'depth {r["depth"][0]:.0f} +{r["depth"][2]:.0f} -{r["depth"][1]:.0f} ppm, acceptance '
                      f'{r["acc"]:.2f}, autocorrelation {r["tau"]:.0f} steps, {r["dt"]:.0f} s', flush=True)


def ratio_depth(r, A):
    """depth difference from a ratio light curve: regression on [trend..., transit shape], 5-sigma clip, refit;
    error scaled by beta (time-averaged red noise)"""
    r = r/np.median(r)
    if np.ptp(r) == 0:                                                 # identical light curves
        return 0.0, 0.0, 1.0, 0.0
    k = np.ones(len(r), bool)
    for _ in range(2):
        p, *_ = np.linalg.lstsq(A[k], r[k], rcond=None)
        e = r - A @ p
        k = clip(e)
    p, *_ = np.linalg.lstsq(A[k], r[k], rcond=None)
    e = (r - A @ p)[k]
    cov = np.linalg.inv(A[k].T @ A[k])*(e**2).sum()/(k.sum() - A.shape[1])
    bt = max(beta(e, [2, 4, 8, 16, 32]), 1.0)
    return -p[-1]*1e6, np.sqrt(cov[-1, -1])*1e6, bt, e.std()*1e6


def ratio_design(v, D):
    T = target(v)
    W = np.load(OUT/v/'white_mcmc.npz')
    wp = json.loads(str(W['par']))
    sel = W['sel']
    cfg = config(v)
    M = Model(D['t'][sel], D['th'][sel], D['texp'], T['per'], cfg['kind'])
    shape = 1 - M.transit(wp)
    shape = shape/shape.max()
    x = M.x
    cols = [np.ones_like(x), x] + ([x**2] if 'quad' in cfg['kind'] else []) + \
           ([np.exp(-M.th/wp['tau'])] if 'exp' in cfg['kind'] else []) + [shape]
    return np.stack(cols, -1), sel


def diff(v):
    """depth(new) - depth(current) per touched box: the ratio of the two light curves regressed on the white-light
    transit shape, with the systematics form of the spectra (shared noise cancels)"""
    D = load(v)
    A, sel = ratio_design(v, D)
    out = []
    for j in np.where(D['good'] & D['aff'])[0]:
        d, e, bt, sd = ratio_depth(D['F']['grow'][sel, j]/D['F']['box'][sel, j], A)
        out.append((j, D['wlb'][j], d, e, bt, sd))
    out = np.array(out)
    lines = [f'{v}: depth(new step) - depth(current step) per touched box, from the ratio light curve '
             f'(error x beta for red noise)', '  box  wavelength  diff ppm  error  beta  ratio rms ppm']
    for j, w, d, e, b, s_ in out:
        lines.append(f'  {int(j):3d}  {w:6.3f}  {d:+8.0f}  {e*b:5.0f}  {b:.2f}  {s_:6.0f}')
    w = 1/(out[:, 3]*out[:, 4])**2
    mu = (out[:, 2]*w).sum()/w.sum()
    chi = (((out[:, 2] - mu)*np.sqrt(w))**2).sum()
    lines.append(f'  weighted mean {mu:+.0f} +- {1/np.sqrt(w.sum()):.0f} ppm, chi2 about it {chi:.1f}/{len(out) - 1}; '
                 f'about zero {((out[:, 2]**2)*w).sum():.1f}/{len(out)}')
    txt = '\n'.join(lines)
    print(txt, flush=True)
    (OUT/v/'diff.txt').write_text(txt + '\n')
    np.save(OUT/v/'diff.npy', out)


if __name__ == '__main__':
    stage, visit = sys.argv[1], sys.argv[2]
    if stage == 'white_mcmc' and len(sys.argv) > 3:
        white_mcmc(visit, sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    else:
        {'white': white, 'white_mcmc': white_mcmc, 'spec': spec, 'diff': diff,
         'spec_zero': lambda v_: spec(v_, 'zero'), 'spec_zcal': lambda v_: spec(v_, 'zcal'), 'spec_zopt': lambda v_: spec(v_, 'zopt')}[stage](visit)
