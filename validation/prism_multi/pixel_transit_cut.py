"""Where to stop using the groups of a column: a cut chosen on real transits.

For each column (rows 11-19 summed) and block of 20 integrations, the physical model turns the counts
gained in each group into one estimate of the dimming: e(t) = sum_g w_g R_g y_g(t) / sum_g w_g R_g^2,
with R_g the model's change of the group's counts per unit dimming and w_g = 1/var(y_g). Groups are
kept while the brightest pixel of the column (or of the column and its two neighbours) has recorded
less than L at the end of the group. The reference keeps only the groups below 30 kDN, where the
per-group test (pixel_transit_response.py) finds the model consistent.

For each cut L, the light curve of the difference e_L(t) - e_ref(t) is fitted with a transit shape
(measured from the columns outside the patch, so independent of all estimators) and a quadratic in
time. Its amplitude is the depth error a cut at L adds to that column (ppm of depth), with its own
error from the scatter of the difference. Pooled over the columns and the four TRAPPIST-1 1331 visits:
mean (a bias common to the columns) and excess scatter over the errors (errors of single columns).
The cut is the highest L before which neither is significant and the bias stays below TOL ppm. It is
then checked on TRAPPIST-1 o013 (never used by the model) and WASP-39 (held out).

The same difference against the reference is reported for the pipeline-style treatments: CRDS
linearity 0024 with saturation 0028 (pixel only and grown to the 8 neighbours), the lamp curve with
per-pixel terms, each with a line through the kept groups of each pixel (equal weights); also with the
same cut L applied to their groups.
  python prism_multi/pixel_transit_cut.py <tag> <t1new tag> <run args of the tag ...>   (from validation/)
Output: runs/prism_multi/pixel/transit_cut_<tag>.txt, .npz (light curves of the chosen cut)
"""

import glob
import os
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

TAG, TAGN, RUNARGS = sys.argv[1], sys.argv[2], sys.argv[3:]
OUT = Path('runs/prism_multi/pixel')
TOL = 30.                                        # ppm: largest common depth error accepted
REFL = 3e4                                       # reference: groups below 30 kDN
NOG1 = os.environ.get('PTC_NOG1') == '1'          # drop group 1 (carries the bias level) from reference and cuts
SHAPE_RUN = os.environ.get('PTC_SHAPE') == 'run'  # baseline of the template: running median of the out-of-transit
                                                  # flux (follows ramps and drifts) instead of a quadratic
TRIM_H = float(os.environ.get('PTC_TRIM', '0'))    # hours dropped at the start of each visit in the depth fits
RESET = os.environ.get('PTC_RESET') == '1'        # subtract each row's reset level in time (faint and unlit columns,
                                                  # sci_reset_level.py) from every read
SUF = ('_nog1' if NOG1 else '') + ('_run' if SHAPE_RUN else '') + (f'_trim{TRIM_H:g}' if TRIM_H else '') + \
      ('_reset' if RESET else '')
LS = [3e4, 3.5e4, 4e4, 4.3e4, 4.6e4, 4.9e4, 5.1e4, 5.3e4, 5.5e4, 5.7e4, np.inf]
z = np.load(OUT/f'phys_{TAG}.npz')
zn = np.load(OUT/f'phys_{TAGN}.npz')

sys.argv = ['pixel_phys.py', '_cut', '0'] + RUNARGS
src = open('prism_multi/pixel_phys.py').read().split('# ---------------------------------------------------------------- fit')[0]
P = {'__name__': 'pp', '__file__': 'prism_multi/pixel_phys.py'}
exec(compile(src, 'prism_multi/pixel_phys.py', 'exec'), P)
jnp, predict = P['jnp'], P['predict']
rows, cols, NR, NC = P['rows'], P['cols'], P['NR'], P['NC']
x, h, wq = z['x'], jnp.asarray(z['h']), z['wq']
RSEL = (rows >= 11) & (rows <= 19)


def first_group(tag):
    return float(next(ln.rsplit('first group ', 1)[1].split()[0] for ln in open(OUT/f'phys_{tag}.log')
                      if 'held-out' in ln and 'first group' in ln))


VIS = {'trappist1a': ('runs/prism_multi/ramps_trappist1_1331o001', 'superbias_0299', 0.006),
       'trappist1b': ('runs/prism_multi/ramps_trappist1_1331o002', 'superbias_0299', 0.006),
       'trappist1c': ('runs/prism_multi/ramps_trappist1_1331o003', 'superbias_0299', 0.006),
       'trappist1d': ('runs/prism_multi/ramps_trappist1_1331o104', 'superbias_0299', 0.006),
       'trappist1new': ('runs/prism_multi/means/ramps_trappist1_9256o013', 'superbias_0546', 0.007),
       'wasp39': ('runs/prism_multi/ramps_wasp39', 'superbias_0299', 0.022)}
SELECT = ['trappist1a', 'trappist1b', 'trappist1c', 'trappist1d']


def gains(A, axis):
    return np.diff(np.concatenate([np.zeros_like(np.take(A, [0], axis)), A], axis), axis=axis)


def model_R(k, ng, D0):
    """Change of the counts gained per group and column (rows 11-19) per unit dimming (secant over D0)."""
    if k == 'trappist1new':
        lam, w, fg = zn['test_light'], zn['test_wq'], (first_group(TAGN) - 1)*100
    elif k in P['idx']:
        lam = np.exp(x[slice(*P['idx'][k])].reshape(NR, NC))
        w, fg = wq, float(z['fg'][list(P['TRAIN']).index(k)])
    else:
        lam, w, fg = z['test_light'], z['test_wq'], (first_group(TAG) - 1)*100
    g = [gains(np.asarray(predict(jnp.asarray(lam*(1 - d)), jnp.asarray(w), h, fg, ng)[0]), 0)[:, RSEL].sum(1)
         for d in (0., D0)]
    return (g[0] - g[1])/D0


# ---------------------------------------------------------------- pipeline-style treatments
REFS = Path.home()/'crds_cache/references/jwst/nirspec'
SAT = fits.getdata(REFS/'jwst_nirspec_saturation_0028.fits', 'SCI').astype(float)
LIN = fits.getdata(REFS/'jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)
LAMPDIR, SC_L = Path('runs/prism_multi/brainstorm'), 6e4
E = np.load(LAMPDIR/'lamp_own_curve.npy')
LP = np.load(LAMPDIR/'lamp_pixel_curves.npz')


def line_flux(X, kind, grow, rr, cc, bias, gmax=None):
    """Column flux (rows 11-19) per block: per-pixel curve, saturation flags, line through kept groups.
    X (blocks, groups, rows, cols) above the superbias; gmax (cols,) optional cut on the groups."""
    top = (SAT[np.ix_(64 + rr, 1024 + cc)] - bias)[None, None]
    if kind == 'crds':
        lin = LIN[:, 64 + rr][:, :, 1024 + cc]
        Y = sum(c*np.minimum(X, top)**k for k, c in enumerate(lin))
    else:
        PA, PB = (np.nan_to_num(LP[q][np.ix_(rr, cc)]) for q in ('a', 'b'))
        u = np.minimum(X, top)/SC_L
        Y = (u + sum(c*u**(n + 2) for n, c in enumerate(E)) + PA*u**2 + PB*u**3)*SC_L
    hit = X >= top
    if grow:
        H = np.pad(hit, ((0, 0), (0, 0), (1, 1), (1, 1)))
        hit = np.zeros_like(hit)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                hit |= H[:, :, 1 + dy:H.shape[2] - 1 + dy, 1 + dx:H.shape[3] - 1 + dx]
    keep = ~np.maximum.accumulate(hit, axis=1)
    ng = X.shape[1]
    if gmax is not None:
        keep &= (np.arange(ng)[:, None] < gmax[None, :])[None, :, None, :]
    keep[:, 0] = True                            # the pipeline keeps a first group
    g = np.arange(1., ng + 1.)[None, :, None, None]
    w = keep.astype(float)
    n = w.sum(1)
    gm, ym = (w*g).sum(1)/n, (w*Y).sum(1)/n
    sl = (w*(g - gm[:, None])*(Y - ym[:, None])).sum(1)/np.maximum((w*(g - gm[:, None])**2).sum(1), 1e-9)
    sl = np.where(n == 1, Y[:, 0], sl)
    return sl[:, (rr >= 11) & (rr <= 19)].sum(1)            # (blocks, cols)


# ---------------------------------------------------------------- fits of light curves
def shape(T, GA, cols_all):
    """Transit shape p(t) (1 at the deepest) from group-1 counts of columns away from the patch."""
    far = ((cols_all < 80) | (cols_all > 140)) & (np.median(GA, 0) > 2e3)
    w = GA[:, far].sum(1)
    w = w/np.median(w)
    sm = np.array([np.median(w[max(i - 4, 0):i + 5]) for i in range(len(w))])
    ok = np.ones(len(w), bool)
    for it in range(8 if SHAPE_RUN else 4):
        if SHAPE_RUN and it >= 4:
            # the quadratic found the transits; now a running median of the out-of-transit flux (+-0.75 h),
            # interpolated across the transits, follows ramps and drifts the quadratic cannot
            th = (T - T.min())*24
            base = np.array([np.median(sm[ok & (np.abs(th - ti) < 0.75)]) if (ok & (np.abs(th - ti) < 0.75)).sum() > 20
                             else np.nan for ti in th])
            good = np.isfinite(base) & ok
            base = np.interp(th, th[good], base[good])
        else:
            base = np.polyval(np.polyfit(T[ok] - T.mean(), sm[ok], 2), T - T.mean())
        dip = 1 - sm/base
        ok = dip < 0.1*np.percentile(dip, 99)
    p = np.clip(1 - w/base, 0, None)
    p = np.array([np.median(p[max(i - 2, 0):i + 3]) for i in range(len(p))])   # light smoothing only
    p[ok] = 0.
    return p/np.percentile(p, 99)


def amp(y, T, p):
    """Amplitude of -p in y (n, m) with a quadratic in time; error from the residual scatter."""
    m = (T - T.min())*24 >= TRIM_H
    T, p, y = T[m], p[m], y[m]
    t = (T - T.mean())/np.ptp(T)
    A = np.stack([np.ones_like(t), t, t**2, -p], 1)
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ c
    s = 1.4826*np.median(np.abs(r - np.median(r, 0)), 0)
    return c[3], s*np.sqrt(np.linalg.inv(A.T @ A)[3, 3]), c[0]


def reset_correct(R, T, stem, rows_):
    """PTC_RESET=1: subtract from every read of each row its reset level's change in time (+-5-block mean of the
    faint and unlit bands, out-of-transit mean removed; runs/prism_multi/full/reset_rows_<label>.npz)."""
    if not RESET:
        return R
    zr = np.load(f"runs/prism_multi/full/reset_rows_{Path(stem).name.removeprefix('ramps_')}.npz")
    assert len(zr['T']) == len(T) and np.allclose(zr['T'], T, rtol=0, atol=1e-6), stem
    B = zr['beta_faint']
    Bs = np.array([np.nanmean(B[max(i - 5, 0):i + 6], 0) for i in range(len(B))])
    Bs = np.nan_to_num(Bs - np.nanmean(Bs[(zr['p'] == 0) & zr['goodb']], 0))
    return R - Bs[:, None, np.asarray(rows_), None].astype(R.dtype)


lines, store = [], {}


def log(s):
    print(s, flush=True)
    lines.append(s)


for k, (stem, bname, D0) in VIS.items():
    fs = sorted(glob.glob(stem + '_*.npz'))
    R, T = [], []
    for f in fs:
        zz = np.load(f)
        A = zz['ramps'].astype(float)
        for rr, cc in P['C'].HOT:
            if rr in zz['rows'] and cc in zz['cols']:
                i, j = list(zz['rows']).index(rr), list(zz['cols']).index(cc)
                A[:, :, i, j] = 0.5*(A[:, :, i, j - 1] + A[:, :, i, j + 1])
        R.append(A.astype(np.float32))
        T.append(zz['mid_time'])
    R, T, cols_all, rr = np.concatenate(R), np.concatenate(T), zz['cols'], zz['rows']
    assert (rr == rows).all()
    R = reset_correct(R, T, stem, rr)
    ng = R.shape[1]
    p = shape(T, gains(R[:, :1], 1)[:, 0][:, RSEL].sum(1), cols_all)
    oot = p == 0
    jc = np.isin(cols_all, cols)
    jw = np.isin(cols_all, np.arange(cols[0] - 1, cols[-1] + 2))
    Xw = R[..., jw].astype(float)                # patch and one column either side
    X = Xw[..., 1:-1]
    G = gains(X, 1)[:, :, RSEL].sum(2)           # (blocks, groups, cols)
    peak = np.median(X[oot], 0).max(1)           # (groups, cols): brightest pixel, end of the group
    pw = np.median(Xw[oot], 0).max(1)
    peak3 = np.maximum(np.maximum(pw[:, :-2], pw[:, 1:-1]), pw[:, 2:])
    Rg = model_R(k, ng, D0)                      # (groups, cols)
    t_ = (T - T.mean())/np.ptp(T)
    Bq = np.stack([np.ones_like(t_), t_, t_**2], 1)
    res = G[oot] - (Bq[oot] @ np.linalg.lstsq(Bq[oot], G[oot].reshape(oot.sum(), -1), rcond=None)[0]).reshape(oot.sum(), ng, NC)
    var = (1.4826*np.median(np.abs(res - np.median(res, 0)), 0))**2
    W = Rg/var

    def est(keep):
        """Dimming per block and column from the kept groups (groups, cols)."""
        num = (W*keep)[None]*G
        return num.sum(1)/np.maximum((W*Rg*keep).sum(0), 1e-30)

    ref_keep = peak < REFL
    ref_keep[0] = True
    if NOG1:
        ref_keep[0], ref_keep[1] = False, True
    e_ref = est(ref_keep)
    a_ref, s_ref, _ = amp(e_ref, T, p)
    store[k] = dict(T=T, p=p, peak=peak, peak3=peak3, a_ref=a_ref, s_ref=s_ref, e_ref=e_ref, cuts={})
    log(f'\n{k}: {len(T)} blocks, {int((p > 0.5).sum())} deep in transit; depth of the reference (groups < 30 kDN), '
        f'median over columns {np.median(a_ref)*1e6:.0f} ppm, error of one column {np.median(s_ref)*1e6:.0f} ppm')
    for state, PK in (('column', peak), ('column and neighbours', peak3)):
        for L in LS:
            keep = PK < L
            keep[0] = True
            keep = np.minimum.accumulate(keep, axis=0)
            if NOG1:
                keep[0] = False
                keep[1] = True
            d, s, _ = amp(est(keep) - e_ref, T, p)
            a, sa, _ = amp(est(keep), T, p)
            store[k]['cuts'][(state, L)] = dict(d=d, s=s, a=a, sa=sa, ng=keep.sum(0), e=est(keep))
    # each group alone, for the physical model and for the CRDS and lamp curves (linearised counts gained,
    # column sum): depth minus the physical reference, mean over the columns where the group is below 55 kDN
    store[k]['single'] = {}
    bias0 = fits.getdata(REFS/f'jwst_nirspec_{bname}.fits', 'SCI').astype(float)[np.ix_(rows, cols)]
    lin = LIN[:, 64 + rows][:, :, 1024 + cols]
    PA, PB = (np.nan_to_num(LP[q][np.ix_(rows, cols)]) for q in ('a', 'b'))
    u = X/SC_L
    LIN_C = {'CRDS curve': sum(c*X**kk for kk, c in enumerate(lin)),
             'lamp curve': (u + sum(c*u**(nn + 2) for nn, c in enumerate(E)) + PA*u**2 + PB*u**3)*SC_L}
    for g in range(ng):
        one = np.zeros((ng, NC), bool)
        one[g] = True
        sel = peak3[g] < 5.5e4
        if sel.sum() < 3:
            continue
        d, s_, _ = amp(est(one) - e_ref, T, p)
        out_ = {'physical': (d[sel].mean()*1e6, np.sqrt((s_[sel]**2).sum())/sel.sum()*1e6)}
        for nm, Yc in LIN_C.items():
            Yg = gains(Yc, 1)[:, g][:, RSEL].sum(1)
            d, s_, _ = amp(Yg/np.median(Yg[oot], 0) - e_ref, T, p)
            out_[nm] = (d[sel].mean()*1e6, np.sqrt((s_[sel]**2).sum())/sel.sum()*1e6)
        store[k]['single'][g] = (int(sel.sum()), out_)
    # pipeline-style treatments, with and without the cut on their groups
    bias = fits.getdata(REFS/f'jwst_nirspec_{bname}.fits', 'SCI').astype(float)[np.ix_(rows, cols)]
    for kind, grow, lab in (('crds', 0, 'CRDS, own saturation'), ('crds', 1, 'CRDS, grown saturation'),
                            ('lamp', 1, 'lamp curve, grown saturation')):
        for L in (np.inf, 4.9e4, REFL):
            keep = peak3 < L
            keep[0] = True
            gmax = np.minimum.accumulate(keep, axis=0).sum(0)
            F = line_flux(X, kind, grow, rows, cols, bias, None if np.isinf(L) else gmax)
            ef = F/np.median(F[oot], 0)          # like e: drops by the depth times the shape
            d, s, _ = amp(ef - e_ref, T, p)
            a, sa, _ = amp(ef, T, p)
            store[k]['cuts'][(lab, L)] = dict(d=d, s=s, a=a, sa=sa, e=ef)


def pooled(keys, key):
    """Mean over all columns and visits of the depth difference (columns that keep the same groups as the
    reference add 0), its error; chi2 and excess scatter over the columns that differ; median error of
    one column with this treatment."""
    d = np.concatenate([store[k]['cuts'][key]['d'] for k in keys])*1e6
    s = np.concatenate([store[k]['cuts'][key]['s'] for k in keys])*1e6
    sa = np.concatenate([store[k]['cuts'][key]['sa'] for k in keys])*1e6
    dif = s > 1e-3
    m, e = d.mean(), np.sqrt((s**2).sum())/len(d)
    if dif.sum() < 2:
        return m, e, 1., 0, 0., np.median(sa)
    md = np.median(d[dif])
    chi = ((d[dif] - md)/s[dif])**2
    ex = np.sqrt(max(np.median((d[dif] - md)**2)/0.455 - np.median(s[dif]**2), 0.))
    return m, e, np.median(chi)/0.455, int(dif.sum()), ex, np.median(sa)


log('\n=== choosing the cut on the four TRAPPIST-1 1331 visits (36 columns each) ===')
log('depth of the cut minus the reference (ppm): mean over all columns and visits +- error | robust chi2 per differing column (3-sigma limit) | '
    'excess scatter of one column | median depth error of one column with the cut')
chosen = {}
for state in ('column', 'column and neighbours'):
    log(f'  cut on the brightest pixel of the {state}, at the end of the group:')
    ok = True
    for L in LS:
        m, e, c2, n, ex, sa = pooled(SELECT, (state, L))
        lim = 1 + 3*np.sqrt(2/max(n, 1))*1.25           # median-based chi2: ~1.25x the spread of the mean
        bad = (abs(m) > 2*e and abs(m) > TOL) or (n > 0 and c2 > lim)
        if bad and ok:
            ok = False
        if ok:
            chosen[state] = L
        ngk = np.mean([store[k]['cuts'][(state, L)]['ng'].mean() for k in SELECT])
        log(f'    L {L/1e3:5.1f} kDN, {ngk:.2f} groups kept, {n:3d} column-visits differ: {m:+6.0f} +- {e:3.0f} | {c2:5.2f} ({lim:.2f}) | {ex:5.0f} | '
            f'{sa:4.0f}' + ('   <- fails' if bad else ''))
    log(f'    chosen: L = {chosen[state]/1e3:.1f} kDN')

log('\n=== the chosen cut, and the pipeline-style treatments, against the reference (ppm) ===')
log('mean over columns +- error | robust chi2 per column | excess scatter of one column | median error of one column')
for k in list(VIS):
    grp = SELECT if k == 'trappist1a' else [k]
    if k in SELECT[1:]:
        continue
    nm = 'TRAPPIST-1 1331, four visits' if k == 'trappist1a' else k
    log(f'  {nm}:')
    for key in list(dict.fromkeys([(s, chosen[s]) for s in chosen] + [('column and neighbours', np.inf)])) + \
            [(lab, L) for lab in ('CRDS, own saturation', 'CRDS, grown saturation', 'lamp curve, grown saturation')
             for L in (np.inf, 4.9e4, REFL)]:
        m, e, c2, n, ex, sa = pooled(grp, key)
        lab = (f'physical, cut on {key[0]} at {key[1]/1e3:.1f} kDN' if key[0] in chosen and np.isfinite(key[1])
               else 'physical, all groups' if key[0] in chosen
               else f'{key[0]}' + ('' if np.isinf(key[1]) else f', groups cut at {key[1]/1e3:.0f} kDN'))
        log(f'    {lab:58s} {m:+7.0f} +- {e:3.0f} | {c2:6.2f} | {ex:5.0f} | {sa:4.0f}')
    # white light over the patch
    for key in list(dict.fromkeys([('column and neighbours', chosen['column and neighbours']), ('column and neighbours', np.inf)])) + [
                ('CRDS, grown saturation', np.inf), ('lamp curve, grown saturation', np.inf)]:
        dd = []
        for kk in grp:
            St = store[kk]
            if 'e' in St['cuts'].get(key, {}):
                ew = St['cuts'][key]['e'].mean(1) - St['e_ref'].mean(1)
                d, s, _ = amp(ew[:, None], St['T'], St['p'])
                dd.append((d[0]*1e6, s[0]*1e6))
        if dd:
            log(f'    white (mean of the 36 columns), {key[0]} at {key[1]/1e3:.1f} kDN: '
                + ', '.join(f'{a:+.0f}+-{b:.0f}' for a, b in dd))

log('\n=== each group alone: depth minus the physical reference (groups < 30 kDN), mean over the columns where the '
    'group ends below 55 kDN (ppm) ===')
for k in VIS:
    log(f'  {k}:')
    for g, (nsel, o) in store[k]['single'].items():
        log(f'    group {g + 1} ({nsel:2d} columns): ' + '   '.join(f'{nm} {m:+5.0f} +- {e:3.0f}' for nm, (m, e) in o.items()))

(OUT/f'transit_cut_{TAG}{SUF}.txt').write_text('\n'.join(lines) + '\n')
Lc = chosen['column and neighbours']
np.savez(OUT/f'transit_cut_{TAG}{SUF}.npz', cols=cols, cut_kDN=Lc/1e3,
         **{f'{k}_{q}': v for k, St in store.items()
            for q, v in (('time', St['T']), ('shape', St['p']), ('dimming', St['cuts'][('column and neighbours', Lc)]['e']),
                         ('groups_kept', St['cuts'][('column and neighbours', Lc)]['ng']), ('peak', St['peak3']))})
