"""Spill law v2, in DN on the median ramps, with the shared law fixed: what a flagged pixel's neighbours receive.

spill_model.py v1 refitted the whole law with the post-limit data (the curve then got worse below the limit) and drove
the spill by F_p - dX_p, whose F_p (mean raw group difference) is ~15 % below the light of a filling pixel. Here the
current best model (retrain_defaults 50 kDN, drift M2) is held fixed, with every pixel's levels clipped at the limit
L in its flow terms (a flagged pixel looks like a pixel at the limit):
  c_q,k = dQ_q,k - redistribution_q,k     each group difference as light (curve-corrected, model charge movement out)
  flagged p (level >= L or full):  out_p,k = Lhat_p - c_p,k   (Lhat_p = mean c_p over its own valid differences):
                                   the extra light p no longer holds, beyond the at-limit sharing the flows still give
  receiver q (unflagged, a flagged pixel within 2 rows / 1 column):  excess_q,k = c_q,k - mean c_q while none is near
  law   excess_q,k = sum_p f_p sum_o s_o out_p,k,   o = q - p:
        R1 rows +-1 | R1U rows +-1 x u_q (less arrives as the receiver fills) | SIDE rows +-1 x (w_q - 1/2) |
        R2 rows +-2 | C1 columns +-1 | DG diagonals;   f_p = 1 (shared) or per source pixel (alternating fit)
  routing: a flagged p also passes on what flagged neighbours spill into it (iterated)
Fits on the training visits (median ramps), scored as residual / excess on held-out visits; per-pixel f_p
repeatability between visits (next step); the result feeds spill_flag_test.py.
  PRISM_ARCHIVE=1 python prism_multi/spill_law2.py [split]     (from validation/, PYTHONPATH=prism_multi)
('split': separate coefficients for the source's crossing group difference and its later ones)
Output: runs/prism_multi/diff/spill_law2[_split].{txt,npz}
"""
import sys
from pathlib import Path

import numpy as np

import direction_test as DT
import fill_onset as FO
import flow_law as FL
import joint_depletion as JD
import pixel_boundary_compare as PC
import spill_model as SM
import transit_test_bestmodel as TB

OUT = Path('runs/prism_multi/diff')
LIM = 5e4
TH = FL.m2_theta()
SPLIT = 'split' in sys.argv
NAMES = ['R1', 'R1U', 'SIDE', 'R2', 'C1', 'DG']
NAMES = [n + '/cross' for n in NAMES] + [n + '/after' for n in NAMES] if SPLIT else NAMES
sh = SM.sh
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def resp(X):
    return X*(1 + TB.curve([float(c) for c in TH[:6]], X))


def valid_groups(Xmed):
    """valid group differences (ng-1, nr, nc) of a visit's median ramp: levels below LIM, no full pixel within reach"""
    FL.LFILL, FL.validity = LIM, FO.validity_filled
    return FO.validity_filled(Xmed, JD.REACH)[0]


def light(X, ok):
    """light per pixel (raw group difference): mean over its valid group differences; a pixel with none (its first
    already reaches the ceiling, or one within reach does) takes its first group difference"""
    dX = np.diff(X, axis=0)
    n = ok.sum(0)
    return np.where(n > 0, (dX*ok).sum(0)/np.maximum(n, 1), dX[0])


def redistribution(X, ok=None):
    """M2's charge movement into each pixel per group difference (no curve), levels clipped at LIM.
    ok=None: validity and light from X itself, as in training (a pixel with no valid group difference gets light 0).
    ok given (flag_pipeline, from the visit's median ramp, 2026-12-13): the light follows X's own group differences over
    those fixed valid ones, and a pixel with none takes its first group difference. Why: with recorded levels WASP-39's
    brightest pixels reach the 50 kDN ceiling at group 1 in some blocks and not in others; per-block validity then
    switched the light of a 13x3 region between its value and 0, moving 2-8 % of a column into its neighbour from
    block to block, and light 0 next to lit pixels drives spurious 3-5 % flows. No training row has such a partner
    (robust/screen_rec), so the fit itself is unchanged."""
    FL.LFILL, FL.validity = LIM, FO.validity_filled
    if ok is None:
        ok, F = FO.validity_filled(X, JD.REACH)
    else:
        F = light(X, ok)
        okp = ok.copy()
        okp[0] |= ~ok.any(0)                                       # every pixel has a light: all enter the profile fit
        FL.validity = lambda X_, reach: (okp, F)
    try:
        Xc = np.minimum(X, LIM)
        _, cols = FO.raw_columns(dict(X=Xc, F=F, ok=ok))
        cols = cols + DT.drift_columns(Xc, F)
    finally:
        FL.validity = FO.validity_filled
    return np.nan_to_num(sum(TH[j]*cols[j] for j in range(6, DT.NP) if TH[j] != 0))


def light_terms(X, redist=None):
    """c (K, R, C) light per group difference, flags, Lhat, out"""
    FL.LFILL = LIM
    c = np.diff(resp(X), axis=-3) - (redistribution(X) if redist is None else redist)
    fl = SM.flagged(X)
    nk = (~fl).sum(0)
    Lh = np.where(nk > 0, (c*~fl).sum(0)/np.maximum(nk, 1), c[0])
    out = np.where(fl, Lh[None] - c, 0)
    return c, fl, Lh, out


def features(out, X, Lh, fl=None):
    """spill features per source offset class, (nfeat, ..., K, R, C) (any leading axes); every one linear in its
    coefficient. With fl (SPLIT): each class twice, for the source's crossing group difference (its first flagged one,
    partly below the limit) and for its later ones"""
    u = 0.5*(X[..., 1:, :, :] + X[..., :-1, :, :])/6e4
    w_up = (Lh/np.maximum(Lh + sh(Lh, 2, 0), 1))[..., None, :, :]
    w_dn = (Lh/np.maximum(Lh + sh(Lh, -2, 0), 1))[..., None, :, :]

    def cls(o):
        up, dn = sh(o, 1, 0), sh(o, -1, 0)
        return [up + dn, (up + dn)*u, up*(w_up - 0.5) + dn*(w_dn - 0.5), sh(o, 2, 0) + sh(o, -2, 0),
                sh(o, 0, 1) + sh(o, 0, -1), sh(o, 1, 1) + sh(o, 1, -1) + sh(o, -1, 1) + sh(o, -1, -1)]
    if fl is None:
        return np.stack(cls(out))
    prev = np.concatenate([np.zeros_like(fl[..., :1, :, :]), fl[..., :-1, :, :]], axis=-3)
    oc = out*(fl & ~prev)
    return np.stack(cls(oc) + cls(out - oc))


def predict(s, out, X, Lh, fl=None):
    """sum_j s_j feature_j without holding every feature"""
    return np.tensordot(np.asarray(s, dtype=out.dtype), features(out, X, Lh, fl), 1)


def receivers(c, fl):
    near = np.zeros_like(fl)
    for dr in (-2, -1, 0, 1, 2):
        for dc in (-1, 0, 1):
            near |= sh(fl, dr, dc)
    quiet = ~near & ~fl
    nq = quiet.sum(0)
    base = np.where(nq >= 2, (c*quiet).sum(0)/np.maximum(nq, 1), np.nan)
    m = ~fl & near & np.isfinite(base)[None]
    m[:, :2] = m[:, -2:] = False
    m[..., :17] = m[..., 499:] = False
    for a in (-1, 0, 1):
        m[..., np.clip(FL.HOT + a, 0, 511)] = False
    return m, c - base[None]


def visit_data(v, vf):
    X, nint = FL.levels(v, vf)
    c, fl, Lh, out = light_terms(X)
    m, exc = receivers(c, fl)
    return dict(X=X, c=c, fl=fl, Lh=Lh, out=out, m=m, exc=exc, nint=nint, cen=PC.centre(Lh))


def routed(d, s, fmap, nit=12):
    """deficits with routing: flagged pixels pass on what they receive from flagged neighbours"""
    out0 = d['out']*fmap[None]
    out = out0
    for _ in range(nit):
        rec = predict(s, out, d['X'], d['Lh'], d['fl'] if SPLIT else None)
        out = out0 + np.where(d['fl'], np.maximum(rec, 0), 0)*fmap[None]
    return out


def design(d, fmap, s=None):
    out = routed(d, s, fmap) if s is not None else d['out']*fmap[None]
    Fe = features(out, d['X'], d['Lh'], d['fl'] if SPLIT else None)
    w = 1/np.maximum(d['Lh'], 100)[None]                              # var ~ light: weight receivers by 1/light
    return Fe[:, d['m']].T, d['exc'][d['m']], np.broadcast_to(w, d['m'].shape)[d['m']]


def fit_shared(D, fmaps, s=None):
    A = np.concatenate([design(d, fmaps[v], s)[0] for v, d in D.items()])
    y = np.concatenate([design(d, fmaps[v], s)[1] for v, d in D.items()])
    w = np.concatenate([design(d, fmaps[v], s)[2] for v, d in D.items()])
    sw = np.sqrt(w)
    return np.linalg.lstsq(A*sw[:, None], y*sw, rcond=None)[0]


def resid_ratio(d, s, fmap, route):
    A, y, w = design(d, fmap, s if route else None)
    r = y - A @ s
    return np.sqrt((w*r**2).sum()/(w*y**2).sum())


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375', 'wd1856534')
    vf = FL.visit_files()
    held = [v for v in vf if v.startswith(JD.HELD)] + ['wasp19b']
    sd = np.load(OUT/'saturation_depth.npz')
    reach = sorted(v for v in vf if v in sd.files and sd[v][4] > 0)
    D = {}
    for v in reach:
        d = visit_data(v, vf)
        if d['m'].sum() >= 20:
            D[v] = d
            print(f'  {v}: {d["m"].sum()} receiver group differences', flush=True)
    tr = {v: d for v, d in D.items() if v not in held}
    te = {v: d for v, d in D.items() if v in held}
    ones = {v: np.ones((24, 512)) for v in D}
    log(f'{len(tr)} training, {len(te)} held-out visits with flagged pixels (limit {LIM/1e3:.0f} kDN)')
    out = {}
    for route in (False, True):
        s = fit_shared(tr, ones)
        if route:
            for _ in range(3):
                s = fit_shared(tr, ones, s)
        out[f'shared|route={route}' + ('|split' if SPLIT else '')] = s
        log(f'\n== shared law, routing {route}: ' + ' '.join(f'{n} {x:+.3f}' for n, x in zip(NAMES, s)))
        for k, dd in (('train', tr), ('held', te)):
            rr = {v: resid_ratio(d, s, ones[v], route) for v, d in dd.items()}
            log(f'  {k:5s} residual/excess: median {np.median(list(rr.values())):.3f}; ' + ', '.join(
                f'{v.split("_0")[0][:16]} {x:.3f}' for v, x in rr.items()))
    tag = '_split' if SPLIT else ''
    np.savez(OUT/f'spill_law2{tag}.npz', names=np.array(NAMES), **out)
    (OUT/f'spill_law2{tag}.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
