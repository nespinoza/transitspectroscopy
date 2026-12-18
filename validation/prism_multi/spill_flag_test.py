"""Pipeline-like transit test of per-pixel flags with the spill corrected (spill_model.py), against box flags.

As saturation_cut.py C, per block of 20 integrations: each pixel's rate is the mean of its corrected group differences
before its OWN flag (its level passes LIM, or it fills), set once per exposure from the median ramp ('perblock': per block, as a pipeline sets it per integration); a
3-column box's flux is the sum of its pixels' rates (rows 4-27). Depth of every box minus its depth with box flags at
25 kDN (curve only: charge moved between rows stays in the box), fitted on the difference series so the shared noise cancels: the bias the scheme lets in.
Schemes:
  box   curve + flows           every pixel of the box stops where the box's first pixel is flagged (current choice)
  own   curve                   per-pixel flags, nothing else
  own   curve + flows           per-pixel flags, the current model's charge movement removed (drift model M2)
  own   curve + flows clipped   the same with every level clipped at the limit in the flow terms
  grow  3x3 / 5x3               the 8 neighbours (or +-2 rows x +-1 column) stop with a flagged pixel
  own   ... + spill v2          per-pixel flags, the spill of every flagged neighbour (spill_law2.py, from its observed
                                deficit in that block) removed from each pixel
  hyb   spill v2, skip crossing as above, and the pixels within 2 rows / 1 column of a flagged one drop the single
                                group difference in which it crossed the limit (the spill there is not predictable)
  hyb2  (spill v2 / none)       the neighbours drop every group difference from the source's limit crossing until it
                                has settled (collects < 10 % of its light, median ramp): the filling groups, whose spill
                                depends on when in transit the source fills
Flows: the model's charge movement for the median in- and out-of-transit ramps, interpolated with the transit shape
(as saturation_cut.py C); spill: per block. Visits held out of every fit: TRAPPIST-1 x5, WASP-39.
  PRISM_ARCHIVE=1 python prism_multi/spill_flag_test.py [L=50000] [perblock] [cons] [perbox] [prec] [V=v1,v2] [OFF=n]
  (OFF=n: the 3-column box grid shifted by n columns, to test how much the results depend on where the boxes fall)
Output: runs/prism_multi/diff/spill_flag_test_<L>k.txt
"""
import glob
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

import direction_test as DT
import fill_onset as FO
import flow_law as FL
import joint_depletion as JD
import spill_law2 as S2
import spill_loss as SPL
import spill_lossfun as SLF
import spill_subpix as SP
import spill_model as SM
import transit_test_bestmodel as TB

OUT = Path('runs/prism_multi/diff')
LIM = SM.LIM
REF = 25e3
TH_M2 = FL.m2_theta()
PERBLOCK = 'perblock' in sys.argv            # flags set per block (as per integration) instead of once per exposure
ONLY_CONS = 'cons' in sys.argv               # only the conservation schemes (and box / grow 5x3 for comparison)
OFF = next((int(a_[4:]) for a_ in sys.argv[1:] if a_.startswith('OFF=')), 0)   # 3-column box grid shifted by OFF columns
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def resp(th, X):
    return X*(1 + TB.curve([float(c) for c in th[:6]], X))


def redistribution(X, th, spill):
    """model charge moved into each pixel per group difference, without the curve (and without the spill terms)"""
    FL.LFILL = LIM
    if spill:
        FL.validity = SM.validity_own
        ok, F = SM.validity_own(X, JD.REACH)
        Xc = np.minimum(X, LIM)
    else:
        FL.validity = FO.validity_filled
        ok, F = FO.validity_filled(X, JD.REACH)
        Xc = X
    P = dict(X=Xc, F=F, ok=ok)
    _, cols = FO.raw_columns(P)
    cols = cols + DT.drift_columns(Xc, F)
    return np.nan_to_num(sum(th[j]*cols[j] for j in range(6, DT.NP) if th[j] != 0))


def flags_b(X):
    """(nb, K, R, C): group difference flagged (level passes LIM at its end, or the pixel is full)"""
    dX = np.diff(X, axis=1)
    full = np.cumsum((dX < 0.5*np.maximum(dX[:, :1], 1)) & (X[:, :-1] > 25e3), axis=1) > 0
    return np.cumsum((X[:, 1:] >= LIM) | full, axis=1) > 0


S_V2 = np.load(OUT/'spill_law2.npz')['shared|route=False']


def grow(fl, nr):
    """flag every pixel within nr rows / 1 column of a flagged one, from the same group difference on"""
    g = fl.copy()
    for dr in range(-nr, nr + 1):
        for dc in (-1, 0, 1):
            g |= SM.sh(fl, dr, dc)
    return g


def spill_v2(X, c, fl):
    """spill_law2 shared law per block: out_p = Lhat_p - c_p for flagged p, received by the neighbours"""
    s_ = [float(x) for x in S_V2]
    nk = (~fl).sum(1)
    Lh = np.where(nk > 0, (c*~fl).sum(1)/np.maximum(nk, 1), c[:, 0])
    out = np.where(fl, Lh[:, None] - c, 0).astype(np.float32)
    sh = SM.sh
    u = (0.5*(X[:, 1:] + X[:, :-1])/6e4).astype(np.float32)
    up, dn = sh(out, 1, 0), sh(out, -1, 0)
    w_up = (Lh/np.maximum(Lh + sh(Lh, 2, 0), 1))[:, None]
    w_dn = (Lh/np.maximum(Lh + sh(Lh, -2, 0), 1))[:, None]
    r = (s_[0] + s_[1]*u)*(up + dn) + s_[2]*(up*(w_up - 0.5) + dn*(w_dn - 0.5))
    del up, dn, u
    r += s_[3]*(sh(out, 2, 0) + sh(out, -2, 0)) + s_[4]*(sh(out, 0, 1) + sh(out, 0, -1))
    r += s_[5]*(sh(out, 1, 1) + sh(out, 1, -1) + sh(out, -1, 1) + sh(out, -1, -1))
    return np.where(fl, 0, r).astype(np.float32)


def rates(dY, fl):
    keep = ~fl
    keep[:, 0] |= ~keep.any(1)                                        # nothing below the flag: first difference
    return (dY*keep).sum(1)/keep.sum(1)


def block_files(v):
    """block files of a visit: runs/prism_multi/full/ or, for the blind test, runs/prism_multi/blind/"""
    f = sorted(glob.glob(f'runs/prism_multi/full/full_{v}_*-seg*.npz'))
    return f or sorted(x for x in glob.glob(f'runs/prism_multi/blind/full_{v}_*-seg*.npz') if not x.endswith('.part.npz'))


def load_visit(v, vf, perblock=PERBLOCK):
    """blocks of a held-out visit: levels X (nb, K+1, 24, 512), times, transit shape and fit matrices, curve-corrected
    group differences dY0, flags, and the reference box fluxes (box flags at 25 kDN, curve only)"""
    Xmed, _ = FL.levels(v, vf)
    bad = TB.bad_mask(Xmed)
    lit = np.where((Xmed[1] - Xmed[0]).sum(0) > 300)[0]
    bc = TB.box_cols(max(lit.min(), 16), min(lit.max(), 500))
    if OFF:                                                        # the same grid shifted, boxes kept off the gaps
        gap = set(range(124, 132)) | set(range(256, 259))
        bc = np.array([b + OFF for b in bc if b[-1] + OFF <= min(lit.max(), 500) and not gap & set((b + OFF).tolist())])
    XX, tt = [], []
    for i, f in enumerate(block_files(v)):
        z = np.load(f)
        R = (z['blk'] - z['bgblk'][:, :, None])[:, :, FL.RW]
        R = R[TB.SKIP:] if i == 0 else R
        XX.append(TB.fix(FL.level_of(R, 1), bad[None, None]).astype(np.float32))
        tt.append(z['mid_time'][TB.SKIP:] if i == 0 else z['mid_time'])
        del R
    X = np.concatenate(XX)
    del XX
    t = np.concatenate(tt)
    t = (t - t[0])*24
    pk = Xmed[-1][:, bc].max((0, 2))
    low = pk < 25e3
    dY0 = np.diff(resp(TH_M2, X), axis=1)
    white = dY0.sum(2)[..., bc[low].ravel()].sum((1, 2))
    intr = TB.transit_flags(t, white)
    s = median_filter(white, 7, mode='nearest')
    base = np.polyval(np.polyfit(t[~intr], s[~intr], 1), t)
    shape = 1 - s/base
    shape = np.where(intr | (shape > 0.3*shape[intr].mean()), shape, 0)
    shape /= np.median(shape[intr])
    deep = shape > 0.8
    Xin, Xout = np.median(X[deep], 0).astype(float), np.median(X[~intr], 0).astype(float)
    sin = shape[deep].mean()
    fw = (shape/sin)[:, None, None, None].astype(np.float32)
    A = np.stack([np.ones_like(t), t - t.mean(), shape], -1)
    Pinv = np.linalg.pinv(A)
    Ainv = np.linalg.inv(A.T @ A)[2, 2]
    hi = np.where(pk > 30e3)[0]
    if perblock:
        fl = flags_b(X)
        flr = np.cumsum(X[:, 1:] >= REF, axis=1) > 0
    else:                                                          # once per exposure, from the median ramp
        fl = np.broadcast_to(flags_b(Xmed[None])[0], (len(t),) + Xmed[1:].shape).copy()
        flr = np.broadcast_to((np.cumsum(Xmed[1:] >= REF, axis=0) > 0), fl.shape).copy()
    nkr = (~flr).sum(1)                                            # reference: box flags at 25 kDN, curve only
    nbr = np.repeat(nkr[..., bc].min((1, 3))[..., None], 3, -1)
    flr[..., bc.ravel()] = (np.arange(flr.shape[1])[None, :, None, None] >= nbr.reshape(len(t), 1, 1, -1))
    ref = rates(dY0, flr).sum(1)[:, bc].sum(-1)[:, hi]
    ref = ref/ref.mean(0)
    Wp = None
    if ONLY_CONS:
        cm2 = np.diff(resp(TH_M2, Xmed), axis=0) - S2.redistribution(Xmed)
        Wp, _ = SP.column_profiles(cm2[0], np.unique(bc[hi].ravel()))
    return dict(X=X, t=t, Xmed=Xmed, bc=bc, pk=pk, hi=hi, intr=intr, shape=shape, deep=deep, fw=fw, Xin=Xin,
                Xout=Xout, A=A, Pinv=Pinv, Ainv=Ainv, dY0=dY0, fl=fl, ref=ref, v=v, Xcl=SPL.clamp_frame(v, vf), Wp=Wp)


LAMS = (0.0, 0.15, 0.20, 0.25, 0.30)
LAM_FULL = 0.22                              # lost fraction of a full pixel's light (fully clamped groups, ratio)


def source_states(Xo, Lho, kf, on, k):
    """state of each flagged source in group difference k, from its own median out-of-transit ramp Xo (K+1, nsrc):
    full (settled: records < 10 % of its own recorded rate), fill (reaches its plateau during k: the next group
    difference is settled, or in the last one its deficit passes 15 % of its light), pre (above the limit, not near it)"""
    K = Xo.shape[0] - 1
    dXo = np.diff(Xo, axis=0)
    rec = np.array([dXo[:max(j, 1), i].mean() for i, j in enumerate(kf)])
    full = on & (dXo[k] < 0.1*rec)
    if k + 1 < K:
        fill = on & ~full & (dXo[k + 1] < 0.1*rec)
    else:
        q = np.diff(resp(TH_M2, Xo), axis=0)
        fill = on & ~full & ((Lho - q[k]) > 0.15*Lho)
    return fill, on & ~full & ~fill, full


def detrend(y, oot):
    """residual about a running median over 15 out-of-transit blocks (out-of-transit blocks only)"""
    return y[oot] - median_filter(y[oot], size=(15,) + (1,)*(y.ndim - 1), mode='nearest')


def box_conserve(V):
    """box fluxes (nb, nhi) of the conservation schemes: every pixel of the box, every group difference, curve only
    (charge moved inside the box cancels), plus the charge the box loses in the groups where its sources are flagged:
      lost_k(t) = lost_k(median out of transit) + lam (D_k(t) - D_k(median)),   D_k = sum over the box's sources of
      Lhat_j - dQ_j,k (their deficit). The static part is measured (box light from the groups before its first flag,
      minus the box sum); only the change in transit needs a model: lam per unit deficit (constant, scanned), or the
      box's own slope from the noise (dB_k / d level of its sources at the start of k, out of transit).
    Also returns the noise slopes per box and group difference."""
    X, dY0, Xout, bc, hi, intr = V['X'], V['dY0'], V['Xout'], V['bc'], V['hi'], V['intr']
    flm = flags_b(V['Xmed'][None])[0]
    K = flm.shape[0]
    dQo = np.diff(resp(TH_M2, Xout), axis=0)
    oot = ~intr
    out = {f'cons  lam {lam:.2f}': np.zeros((len(X), len(hi))) for lam in LAMS}
    out['cons  lam noise slope'] = np.zeros((len(X), len(hi)))
    out['cons  no loss corr'] = np.zeros((len(X), len(hi)))
    fint = OUT/f"spill_noise_int_{V['v']}.npy"
    NI = np.load(fint) if fint.exists() else None
    if NI is not None:
        out['cons  lam noise per integration'] = np.zeros((len(X), len(hi)))
        out['cons  lam noise per int - control'] = np.zeros((len(X), len(hi)))
    out['cons  settled groups (box skips filling)'] = np.zeros((len(X), len(hi)))
    out['cons  own ratio all groups'] = np.zeros((len(X), len(hi)))
    out['cons  box lam_ss (settled ratio), all groups'] = np.zeros((len(X), len(hi)))
    out['cons  lam_ss, skip a late fill in the last group'] = np.zeros((len(X), len(hi)))
    PU = np.load(OUT/'spill_lossfun.npz')['profile|steady + transition']
    out['cons  universal loss fn (profile light)'] = np.zeros((len(X), len(hi)))
    CL = np.load(OUT/'spill_counts_law.npy')                     # lam = a + b (receiver counts - 25k)/10k (training)
    out['cons  counts law lam, skip late fill'] = np.zeros((len(X), len(hi)))
    out['cons  counts law lam + counts term, skip late fill'] = np.zeros((len(X), len(hi)))
    out['cons  counts law lam + within-box counts term, skip late fill'] = np.zeros((len(X), len(hi)))
    DLDC_BOX = -0.054/1e4                     # same box, successive clamped groups (TRAPPIST-1 x2, spill_subpix.py)
    # v2 (fixed 2026-12-13 after blind visit 1, before visits 2-3): the lost fraction applies only to sources that
    # reach their clamp (fill / full); pixels above the limit that never clamp lose nothing (their deficit is
    # sharing); a box drops its last group difference when any of its sources reaches the clamp during it
    out['cons v2  clamped sources only, drop a last-group clamp'] = np.zeros((len(X), len(hi)))
    clog = []
    out['cons  universal loss fn, skip clamp at ramp end'] = np.zeros((len(X), len(hi)))
    ulog = []
    lss_log = []
    Xcl = V['Xcl']
    slopes = []
    skipk = [[] for _ in hi]
    skip_last = []
    ustop = {}
    drop_v2 = []
    for j, b in enumerate(hi):
        cols = bc[b]
        f = flm[:, :, cols]
        B = dY0[:, :, :, cols].sum((2, 3)).astype(float)                    # (nb, K)
        Bo = dQo[:, :, cols].sum((1, 2))
        out['cons  no loss corr'][:, j] = B.mean(1)
        if not f.any():
            for name in out:
                out[name][:, j] = B.mean(1)
            continue
        k0 = int(np.argmax(f.any((1, 2))))
        src = f.any(0)
        rr, cc = np.where(src)
        kf = np.argmax(f[:, rr, cc], 0)
        q = dY0[:, :, rr, cols[cc]].astype(float)                          # (nb, K, nsrc)
        qo = dQo[:, rr, cols[cc]]
        Lh = np.stack([q[:, :max(k, 1), i].mean(1) for i, k in enumerate(kf)], -1)          # (nb, nsrc)
        Lho = np.array([qo[:max(k, 1), i].mean() for i, k in enumerate(kf)])
        Lbox = B[:, :k0].mean(1) if k0 > 0 else B[:, 0]
        Lboxo = Bo[:k0].mean() if k0 > 0 else Bo[0]
        corr = {name: np.zeros(len(X)) for name in out if name not in ('cons  no loss corr',
                                                                       'cons  universal loss fn, skip clamp at ramp end')}
        st_lost, st_D, dD_all, lost_all = 0.0, 0.0, np.zeros(len(X)), 0.0
        dD_cl, Dcl_o, last_fill = np.zeros(len(X)), 0.0, False
        dD_cl_last, Dcl_o_last, lost_last_v2 = np.zeros(len(X)), 0.0, 0.0
        late = False
        dD_last, lost_last = np.zeros(len(X)), 0.0
        for k in range(k0, K):
            on = kf <= k
            D = ((Lh - q[:, k])*on).sum(1)
            Do = ((Lho - qo[k])*on).sum()
            lost_o = Lboxo - Bo[k]
            a = (X[:, k, rr, cols[cc]].astype(float)*on).sum(1)
            ra, rb = detrend(a, oot), detrend(B[:, k], oot)
            sl = -(ra*rb).sum()/max((ra*ra).sum(), 1e-9)
            se = np.sqrt(((rb + sl*ra)**2).sum()/(len(ra) - 1)/max((ra*ra).sum(), 1e-9))
            ra0 = detrend((X[:, k - 1, rr, cols[cc]].astype(float)*on).sum(1), oot)
            rc = detrend(B[:, k - 1], oot)                                  # control: one group earlier, before the flag
            ctrl = -(ra0*rc).sum()/max((ra0*ra0).sum(), 1e-9)
            slopes.append((j, k, k - k0, sl, se, ctrl, Do/max(Lho[on].sum(), 1), lost_o/max(Do, 1), V['pk'][b]))
            for lam in LAMS:
                corr[f'cons  lam {lam:.2f}'] += lost_o + lam*(D - Do)
            corr['cons  lam noise slope'] += lost_o + sl*(D - Do)
            Xo = Xout[:, rr, cols[cc]]
            fill, pre, full = source_states(Xo, Lho, kf, on, k)
            Dj = Lh - q[:, k]                                               # (nb, nsrc)
            Djo = Lho - qo[k]
            # proportional regime: the box's own ratio, lost per unit deficit of its settled (and pre) sources
            rat = lost_o/max(Djo[on].sum(), 1)
            corr['cons  own ratio all groups'] += rat*(Dj[:, on].sum(1))
            if not fill.any():
                corr['cons  settled groups (box skips filling)'] += rat*(Dj[:, on].sum(1))
            else:
                skipk[j].append(k)
            if full.any() and not fill.any() and not pre.any():                  # every source settled all along
                st_lost += lost_o
                st_D += Djo[full].sum()
            dD_all += (Dj[:, on] - Djo[on]).sum(1)
            lost_all += lost_o
            clm = fill | full
            dD_cl += (Dj[:, clm] - Djo[clm]).sum(1)
            Dcl_o += Djo[clm].sum()
            if k == K - 1:
                last_fill = bool(fill.any())
                dD_cl_last, Dcl_o_last, lost_last_v2 = (Dj[:, clm] - Djo[clm]).sum(1), Djo[clm].sum(), lost_o
            if k == K - 1:
                # a source that reaches its clamp late in the last group difference: the transition loss is cut
                # by the end of the ramp, and the transit moves how much of it falls inside
                late = bool((fill & (Djo < 0.3*Lho)).any())
                dD_last, lost_last = (Dj[:, on] - Djo[on]).sum(1), lost_o
            if NI is not None:
                row = NI[(NI[:, 0] == j) & (NI[:, 1] == k)]
                lf, lp = (np.nan_to_num(row[0, 3]), np.nan_to_num(row[0, 5])) if len(row) else (LAM_FULL, 0.0)
                dyn = sum(lm*((Dj[:, m] - Djo[m]).sum(1)) for lm, m in ((lf, fill), (lp, pre), (LAM_FULL, full)))
                corr['cons  lam noise per integration'] += lost_o + dyn
                # the pre-flag control of the box's first flagged group (expected 0) taken as an additive offset
                c0 = NI[(NI[:, 0] == j) & (NI[:, 2] == 0)]
                off = float(c0[0, 7]) if len(c0) else 0.0
                dyn = sum(lm*((Dj[:, m] - Djo[m]).sum(1)) for lm, m in ((lf - off, fill), (lp - off if lp else 0.0, pre),
                                                                         (LAM_FULL, full)))
                corr['cons  lam noise per int - control'] += lost_o + dyn
        # universal loss function of the light arrived past the clamp (spill_lossfun.py, training visits): the box
        # flux only sees the ramp total; static part measured, its change from the light per block
        Wp = V['Wp']
        if Wp is not None and np.isfinite(Wp[rr, cols[cc]]).all():
            Fc = dY0[:, :k0][:, :, :, cols].astype(float).sum(2).mean(1)            # (nb, 3) column light per group
            Fco = dQo[:k0][:, :, cols].sum(1).mean(0)
            Lj_t = Wp[rr, cols[cc]][None]*Fc[:, cc]                             # (nb, nsrc)
            Lj_o = Wp[rr, cols[cc]]*Fco[cc]
            Co = Xcl[rr, cols[cc]]
            Co = np.where(np.isfinite(Co), Co, Xout[:, rr, cols[cc]].max(0) + 150)
            th = np.array([SLF.clamp_arrival(Xout[:, r_, cols[c_]], C, L) for r_, c_, C, L in zip(rr, cc, Co, Lj_o)])
            xe_o = Lj_o*(K + 1) - th
            dyn_u = (SLF.Lam(Lj_t*(K + 1) - th[None], PU) - SLF.Lam(Lj_o*(K + 1) - th, PU)[None]).sum(1)
            lost_tot_o = Lboxo*K - Bo.sum() if False else sum(Lboxo - Bo[k] for k in range(k0, K))
            corr['cons  universal loss fn (profile light)'] = lost_tot_o + dyn_u
            # a source whose clamp is within ~2 transit shifts of the ramp end: its lump can leave the ramp in transit;
            # the box then stops before the group in which that source clamps
            late_u = (xe_o > 0) & (xe_o < 2*0.01*Lj_o*(K + 1) + 1500)
            if late_u.any():
                kc = int(min(np.searchsorted(Lj_o[i]*(np.arange(K + 1) + 1.0), th[i]) - 1 for i in np.where(late_u)[0]))
                kc = max(kc, 1)
                keepk = [k for k in range(K) if k < kc]
                use = [k for k in range(k0, K) if k < kc]
                part = sum(Lboxo - Bo[k] for k in use)
                xe_c = Lj_o*kc - th
                dyn_c = (SLF.Lam(Lj_t*kc - th[None], PU) - SLF.Lam(Lj_o*kc - th, PU)[None]).sum(1)
                ustop[j] = (kc, part + dyn_c)
            ulog.append((j, np.round(xe_o/1e3, 1).tolist()))
        else:
            corr.pop('cons  universal loss fn (profile light)', None)
        rec_px = [(r_ + dr, cols[c_]) for r_, c_ in zip(rr, cc) for dr in (-1, 1)
                  if 0 <= r_ + dr < 24 and not flm[:, r_ + dr, cols[c_]].any()]
        if rec_px:
            ri, ci_ = np.array(rec_px).T
            rec_t = 0.5*(X[:, K - 1, ri, ci_] + X[:, K, ri, ci_]).astype(float).mean(1)       # (nb,)
            rec_o = 0.5*(Xout[K - 1, ri, ci_] + Xout[K, ri, ci_]).mean()
        else:
            rec_t, rec_o = np.full(len(X), 25e3), 25e3
        lam_c = float(CL[0] + CL[1]*(rec_o - 25e3)/1e4)
        clog.append((j, round(rec_o/1e3, 1), round(lam_c, 3)))
        late_l = late
        dDl = dD_all - dD_last*late_l
        lostl = lost_all - lost_last*late_l
        Dtot_o = sum(((Lho - qo[k])*(kf <= k)).sum() for k in range(k0, K - 1 if late_l else K))
        corr['cons  counts law lam, skip late fill'] = lostl + lam_c*dDl
        corr['cons  counts law lam + counts term, skip late fill'] = lostl + lam_c*dDl + Dtot_o*CL[1]/1e4*(rec_t - rec_o)
        corr['cons  counts law lam + within-box counts term, skip late fill'] = (lostl + lam_c*dDl
                                                                                + Dtot_o*DLDC_BOX*(rec_t - rec_o))
        if last_fill:
            v2 = (lost_all - lost_last_v2) + lam_c*(dD_cl - dD_cl_last) + (Dcl_o - Dcl_o_last)*DLDC_BOX*(rec_t - rec_o)
        else:
            v2 = lost_all + lam_c*dD_cl + Dcl_o*DLDC_BOX*(rec_t - rec_o)
        corr['cons v2  clamped sources only, drop a last-group clamp'] = v2
        if last_fill:
            drop_v2.append(j)
        lss = st_lost/st_D if st_D > 0 else 0.23
        lss_log.append((j, lss, st_D > 0))
        corr['cons  box lam_ss (settled ratio), all groups'] = lost_all + lss*dD_all
        corr['cons  lam_ss, skip a late fill in the last group'] = (lost_all - lost_last*late) + lss*(dD_all - dD_last*late)
        if late:
            skip_last.append(j)
        for name, cv in corr.items():
            if name == 'cons  settled groups (box skips filling)':
                kk = [k for k in range(K) if k not in skipk[j]]
                out[name][:, j] = (B[:, kk].sum(1) + cv)/len(kk)
            elif name == 'cons  lam_ss, skip a late fill in the last group' and j in skip_last:
                out[name][:, j] = (B[:, :K - 1].sum(1) + cv)/(K - 1)
            elif name.startswith('cons  counts law') and j in skip_last:
                out[name][:, j] = (B[:, :K - 1].sum(1) + cv)/(K - 1)
            elif name.startswith('cons v2') and j in drop_v2:
                out[name][:, j] = (B[:, :K - 1].sum(1) + cv)/(K - 1)
            else:
                out[name][:, j] = (B.sum(1) + cv)/K
        name = 'cons  universal loss fn, skip clamp at ramp end'
        if j in ustop:
            kc, cvu = ustop[j]
            out[name][:, j] = (B[:, :kc].sum(1) + cvu)/kc
        elif 'cons  universal loss fn (profile light)' in corr:
            out[name][:, j] = (B.sum(1) + corr['cons  universal loss fn (profile light)'])/K
        else:
            out[name][:, j] = B.mean(1)
        if 'cons  universal loss fn (profile light)' not in corr:
            out['cons  universal loss fn (profile light)'][:, j] = B.mean(1)
    if 'perbox' in sys.argv:
        print('  universal loss fn: light past the clamp at the ramp end per source (kDN) ' + ' '.join(
            f'{j}:{x}' for j, x in ulog) + f'; boxes stopped before a late clamp {sorted(ustop)}', flush=True)
        print('  counts law per box (receivers kDN, lam): ' + ' '.join(f'{j}:{a}/{b_}' for j, a, b_ in clog), flush=True)
        print('  lam_ss per box (settled ratio; 0.23 where no settled group): ' + ' '.join(
            f'{j}:{x:.3f}{"" if m else "*"}' for j, x, m in lss_log) + f'; last group skipped in boxes {skip_last}',
            flush=True)
    return out, np.array(slopes)


def main():
    vf = FL.visit_files()
    res = {}
    SLP = {}
    prec = {}
    vsel = next((a.split('=')[1].split(',') for a in sys.argv[1:] if a.startswith('V=')), TB.VISITS)
    for v in vsel:
        if not glob.glob(f'runs/prism_multi/full/full_{v}_*-seg*.npz') and block_files(v):
            vf[v] = block_files(v)                                   # blind visit: its own blocks, not the archive copy
        V = load_visit(v, vf)
        Fbox, SLP[v] = box_conserve(V)
        X, t, Xmed, bc, pk, hi, fw, Xin, Xout = (V[k] for k in ('X', 't', 'Xmed', 'bc', 'pk', 'hi', 'fw', 'Xin', 'Xout'))
        A, Pinv, Ainv, dY0, fl, ref = (V[k] for k in ('A', 'Pinv', 'Ainv', 'dY0', 'fl', 'ref'))
        del V
        Fb = {}
        # box flags: every pixel of a box stops at the box's first flagged group difference
        nk = (~fl).sum(1)
        nbox = np.repeat(nk[..., bc].min((1, 3))[..., None], 3, -1)       # (nb, nbox, 3)
        cin, cout = (redistribution(Xin, TH_M2, False).astype(np.float32),
                     redistribution(Xout, TH_M2, False).astype(np.float32))
        dY = dY0 - (cout[None] + fw*(cin - cout)[None]).astype(np.float32)
        flb = fl.copy()
        kk = np.arange(fl.shape[1])[None, :, None, None]
        flb[..., bc.ravel()] = (kk >= nbox.reshape(len(t), 1, 1, -1))
        Fb['box   curve + flows'] = rates(dY, flb)
        if not ONLY_CONS:
            Fb['own   curve'] = rates(dY0, fl)
            Fb['own   curve + flows'] = rates(dY, fl)
        del dY
        # the current model with levels clipped at the limit (a flagged pixel looks like one at the limit)
        cin, cout = (S2.redistribution(Xin).astype(np.float32), S2.redistribution(Xout).astype(np.float32))
        c = dY0 - (cout[None] + fw*(cin - cout)[None]).astype(np.float32)
        if not ONLY_CONS:
            Fb['own   curve + flows clipped'] = rates(c, fl)
            Fb['grow  3x3, curve + flows'] = rates(c, grow(fl, 1))
        Fb['grow  5x3, curve + flows'] = rates(c, grow(fl, 2))
        if not ONLY_CONS:
            dXm = np.diff(Xmed, axis=0)
            settled = np.cumsum((dXm < 0.1*np.maximum(dXm[:1], 1)) & (Xmed[:-1] > 25e3), axis=0) > 0
            trans = np.broadcast_to(flags_b(Xmed[None])[0] & ~settled, fl.shape)
            Fb['hyb2  no spill corr, nbrs skip filling'] = rates(c, fl | (grow(trans, 2) & ~fl))
            c -= spill_v2(X, c, fl)
            Fb['own   curve + flows + spill v2'] = rates(c, fl)
            prev = np.concatenate([np.zeros_like(fl[:, :1]), fl[:, :-1]], axis=1)
            cross = grow(fl & ~prev, 2) & ~fl                          # neighbours' group difference of the crossing
            Fb['hyb   spill v2, nbrs skip crossing'] = rates(c, fl | cross)
            skip = grow(trans, 2) & ~fl                                # neighbours skip the source's filling groups
            Fb['hyb2  spill v2, nbrs skip filling'] = rates(c, fl | skip)
        del c, dY0
        Fb = {name: r.sum(1)[:, bc].sum(-1)[:, hi] for name, r in Fb.items()}
        Fb.update(Fbox)
        for name, y in Fb.items():
            y = y/y.mean(0) - ref
            p = Pinv @ y
            e = y - A @ p
            res[(v, name)] = (-p[2], np.sqrt(Ainv*(e**2).sum(0)/(len(t) - 3)), pk[hi])
            if 'prec' in sys.argv:                                     # absolute depth precision of the scheme
                ya = y + ref
                pa = Pinv @ ya
                ea = ya - A @ pa
                prec[(v, name)] = (np.sqrt(Ainv*(ea**2).sum(0)/(len(t) - 3)), pk[hi])
            if 'perbox' in sys.argv and name == 'cons  lam 0.25':
                b20, b25 = res[(v, 'cons  lam 0.20')][0], -p[2]
                lz = 0.20 + 0.05*(-b20)/np.where(np.abs(b25 - b20) > 1e-9, b25 - b20, np.nan)
                log(f'  {v} lam that zeroes each box (peak > 50 kDN; columns): ' + ' '.join(
                    f'{bc[hi[j]][0]}:{x:.3f}' for j, (x, q_) in enumerate(zip(lz, pk[hi])) if q_ >= 50e3))
            if 'perbox' in sys.argv and name.startswith(('cons  lam noise per', 'cons  lam 0.25', 'grow  5x3', 'cons  own', 'cons  settled', 'cons  box lam_ss', 'cons  lam_ss', 'cons  universal', 'cons  counts', 'cons v2', 'box   ')):
                log(f'  {v} {name:32s} per box (peak > 50 kDN), ppm: ' + ' '.join(
                    f'{j}:{x*1e6:+.0f}' for j, (x, q_) in enumerate(zip(-p[2], pk[hi])) if q_ >= 50e3))
        nflag = fl[..., bc.ravel()].any((0, 1)).sum()
        log(f'{v}: {len(t)} blocks, {len(hi)} boxes > 30 kDN, pixels flagged in some block {nflag}')
        del X, fl
    groups = {'TRAPPIST-1 (5 visits)': [v for v in TB.VISITS if v.startswith('trappist1')], 'WASP-39': ['wasp39'],
              'TRAPPIST-1 blind': [v for v in vsel if v.startswith('trappist1') and v not in TB.VISITS]}
    groups = {k: vv for k, vv in groups.items() if vv}
    log(f'\n=== depth(scheme, limit {LIM/1e3:.0f} kDN) - depth(box flags at 25 kDN, curve only), ppm; spill law v2 (spill_law2.py), model levels clipped at the limit')
    names = list(dict.fromkeys(k[1] for k in res))
    for name in names:
        for gname, vv in groups.items():
            vv = [v for v in vv if (v, name) in res]
            if not vv:
                continue
            cells = []
            for lo, hi_ in ((30e3, 50e3), (50e3, 1e6), (30e3, 1e6)):
                d = np.concatenate([res[(v, name)][0][(res[(v, name)][2] >= lo) & (res[(v, name)][2] < hi_)]
                                    for v in vv])
                e = np.concatenate([res[(v, name)][1][(res[(v, name)][2] >= lo) & (res[(v, name)][2] < hi_)]
                                    for v in vv])
                if len(d) == 0:
                    cells.append(' ' * 27)
                    continue
                w = 1/e**2
                mu = (d*w).sum()/w.sum()
                chi = (((d - mu)/e)**2).sum()
                cells.append(f'{mu*1e6:+6.0f}+-{1e6/np.sqrt(w.sum()):3.0f} (chi2 {chi:5.1f}/{len(d) - 1:2d})')
            log(f'  {name:28s} {gname:22s} peak 30-50k {cells[0]}  peak >50k {cells[1]}  all {cells[2]}')
    log('\n=== box noise slope -dB_k/d(level of its flagged sources at the start of k), out of transit, block to block '
        '(= local fraction of their extra charge the box loses), boxes with peak > 50 kDN')
    for gname, vv in groups.items():
        if not any(v in SLP and len(SLP[v]) for v in vv):
            continue
        S = np.concatenate([SLP[v] for v in vv if v in SLP and len(SLP[v])])
        S = S[S[:, 8] >= 50e3]
        for dk in range(int(S[:, 2].max()) + 1):
            m = S[:, 2] == dk
            if m.sum() < 2:
                continue
            w = 1/S[m, 4]**2
            mu = (S[m, 3]*w).sum()/w.sum()
            chi = (((S[m, 3] - mu)/S[m, 4])**2).sum()
            log(f'  {gname:22s} group difference box flag +{dk}: n {m.sum():3d}  slope {mu:+.3f} +- {1/np.sqrt(w.sum()):.3f} '
                f'(chi2 {chi:6.1f}/{m.sum() - 1}), control one group earlier {np.median(S[m, 5]):+.3f}; median ramp: '
                f'deficit/light {np.median(S[m, 6]):.2f}, lost/deficit {np.median(S[m, 7]):.3f}')
    if prec:
        log('\n=== absolute depth precision per box (white-noise residual of the box light curve), median over boxes, ppm')
        refp = {}
        for name in names:
            for gname, vv in groups.items():
                vv = [v for v in vv if (v, name) in prec]
                if not vv:
                    continue
                e = np.concatenate([prec[(v, name)][0][prec[(v, name)][1] >= 50e3] for v in vv])
                if name.startswith('box'):
                    refp[gname] = e
                rel = f' ({np.median(e/refp[gname]):.3f} x box flags)' if gname in refp and len(refp[gname]) == len(e) else ''
                log(f'  {name:40s} {gname:22s} peak > 50k: {np.median(e)*1e6:6.0f}{rel}')
    np.savez(OUT/f'spill_flag_test_{LIM/1e3:.0f}k_slopes.npz', **{v: s_ for v, s_ in SLP.items()})
    (OUT/f'spill_flag_test_{LIM/1e3:.0f}k{"_perblock" if PERBLOCK else ""}{"_cons" if ONLY_CONS else ""}{f"_off{OFF}" if OFF else ""}.txt').write_text(
        '\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
