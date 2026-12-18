"""The zero group as a measurement: what it holds besides light, and how to use it in the pipeline (WASP-39 b first).

Intuition. On recorded levels the first read counts from the reset, so it holds the charge of the zero group (reset to
first read): one more frame of light, read at the gentle low-level part of the response (0-28 kDN in WASP-39's
brightest pixels, where their first group difference already climbs 28-50 kDN). Alone, on the pixels above 5 kDN, it
gave 82-89 / 49 ppm against SOSS with almost no slope-factor pattern (flag_pipeline_zero.py), but its depths sat
~240 ppm shallower than the group differences at 2.0-2.8 um. Before using it, find out what else it holds:
  - an additive term (static per-pixel bias offset against the superbias, 9-18 DN; the rows' reset level, which drifts
    in time and is in the first read only): it dilutes or deepens a depth by (term)/(zero group);
  - the aperture: summing only the core pixels does not conserve charge shared with the wings (level-dependent
    sharing) and moves with the trace;
  - the zero group's own exposure: its ratio to a group difference is ~0.986-0.993 in column sums (same in TRAPPIST-1),
    a constant scale that cancels in a depth as long as it does not change with the light.
Found (diag, 2026-12-14): the shallow red depths were the aperture. Charge migrates out of a bright pixel already during
the zero group (the M2 flows take 4-9 % of a core pixel's charge per group difference at 20-50 kDN; ~1-3 % at 0-28
kDN), so a sum over the core pixels alone loses a level-dependent share. Over all rows of the box the zero group agrees
with the group differences once the rows' reset level (faint bands, sci_reset_level.py) is taken out: the additive term
implied in the clean boxes goes from -269 +- 43 to +1 +- 43 DN per box. All rows carry the zero group's reset (kTC) noise
of the faint pixels, though (115 against 75 ppm per touched box).

So in the pipeline (combine, scheme) every pixel's rate is a weighted mean of its zero group and its unflagged group
differences (curve + flows, plus each pixel's own response f_p). The weight of a read is the inverse of its visit-level
variance: noise / n_integrations + (leftover of the response at the read's top level x charge)^2, the leftover from
112 other usual-position visits (leftover_vs_level.txt, 0.08 % below 20 kDN to 0.45 % at 45-50 kDN); the zero group's
variance also holds the bias offset's measured spread (13 DN, a prior, never fixed at 0), so faint pixels barely use
it. Pixels within +-2 rows and +-1 column of a pixel flagged by its own level take that pixel's weights (the grow 5x3
region), so charge that migrates between them is measured over the same reads (copying weights from any brighter
pixel instead chains zero-group-only weights 2 rows further from pixels flagged only by the grow; same scores on
WASP-39, but clean TRAPPIST-1 boxes then move 36 instead of 19 ppm rms). The rows' reset level is subtracted from the zero group
where it was measured. Flagged group differences get no weight; a pixel flagged from its first keeps only its zero
group, never the first group difference.

Stages (from validation/, PYTHONPATH=prism_multi):
  python prism_multi/zero_group_model.py diag <visit>      depths of the zero group in several apertures and with the
                                                            rows' reset level removed, against the group differences
  python prism_multi/zero_group_model.py combine <visit>   weighted reads in the saved columns (extract_dy.npz) for
                                                            several weight choices; depths from ratio light curves
  python prism_multi/zero_group_model.py scheme <visit>    the chosen weights as a third scheme ('zero') for the fits:
                                                            zero_scheme.npz; then flag_pipeline_fit.py spec_zero <visit>
  python prism_multi/zero_group_model.py compare <visit>   emcee depths of the three schemes; SOSS scores for WASP-39
Products: runs/prism_multi/pipeline/<visit>/zgm_*.npz/txt/png, zero_scheme.npz; recorded levels of every block cached
in X_blocks.npy (float32, 252 MB for WASP-39, 123 MB per TRAPPIST-1 visit; delete when done).
"""
import json
import sys

import numpy as np

import flag_pipeline as FPL
import flag_pipeline_fit as P
import flag_pipeline_levels as LV
import flag_pipeline_pixel as PX
import flag_pipeline_plots as FP
import flag_pipeline_zero as ZZ
import flow_law as FL
import spill_flag_test as SF
import transit_test_bestmodel as TB

CH = 64                                                     # blocks per chunk when applying the response


def xblocks(v):
    """recorded levels (nb, ng, 24, 512) of every block, bad pixels fixed as in the pipeline; cached (memory-mapped)"""
    f = P.OUT/v/'X_blocks.npy'
    if not f.exists():
        ze = np.load(P.OUT/v/'extract.npz')
        bad = ze['bad']
        ipc = ze['ipc'] if 'ipc' in ze else 0.0                    # hot pixels' IPC charge (flag_pipeline.ipc_ramp)
        out = []
        for g in SF.block_files(v):
            zz = np.load(g)
            R = (zz['blk'] - zz['bgblk'][:, :, None])[:, :, FL.RW]
            out.append((TB.fix(FL.level_of(R, 1), bad[None, None]) - ipc).astype(np.float32))
            del R
        np.save(f, np.concatenate(out))
        del out
    return np.load(f, mmap_mode='r')


def response(kind):
    """X (nb, ng, 24, 512) -> linear charge, shared curve or with each pixel's own f_p"""
    if kind == 'curve':
        return lambda X: SF.resp(SF.TH_M2, X)
    a, cap = PX.fpix(kind.split()[-1])
    return lambda X: PX.resp_pix(X, a, cap)


def rowsums(v, kind, apertures):
    """sums over rows of the linearised reads, per block, read and column, for row apertures {name: (24, 512) bool};
    cached per response kind"""
    f = P.OUT/v/f'zgm_rowsums_{kind.replace(" ", "_")}.npz'
    if f.exists():
        q = np.load(f)
        if all(k in q.files for k in apertures):
            return {k: q[k] for k in apertures}
    X = xblocks(v)
    fn = response(kind)
    out = {k: [] for k in apertures}
    for i in range(0, len(X), CH):
        Y = fn(np.asarray(X[i:i + CH], dtype=np.float32)).astype(np.float32)
        for k, m in apertures.items():
            out[k].append((Y*m[None, None]).sum(2))
        del Y
    out = {k: np.concatenate(x) for k, x in out.items()}
    np.savez(f, **out)
    return out


def apertures(Xmed):
    """rows within +-r of each column's brightest row (zero group of the median ramp), and all rows"""
    pk = np.argmax(Xmed[0], 0)
    rows = np.arange(Xmed.shape[1])[:, None]
    ap = {f'+-{r} rows': np.abs(rows - pk[None]) <= r for r in (1, 2, 3, 5)}
    ap['all rows'] = np.ones(Xmed.shape[1:], bool)
    ap['R0 > 5 kDN'] = Xmed[0] > ZZ.R0MIN
    return ap


def reset_rows(v, nb):
    """the rows' reset level in time (DN per pixel, relative to the background rows) from the faint bands
    (sci_reset_level.py), rows 4-27, +-5-block running mean, its visit median taken out; None if not measured"""
    f = FL.Path('runs/prism_multi/full')/f'reset_rows_{v}.npz'
    if not f.exists():
        return None
    q = np.load(f)
    b = q['beta_faint'][:, FL.RW].astype(float)
    assert len(b) == nb
    ok = q['goodb']
    sm = np.array([np.nanmean(np.where(ok[max(i - 5, 0):i + 6, None], b[max(i - 5, 0):i + 6], np.nan), 0)
                   for i in range(nb)])
    return sm - np.nanmedian(sm, 0)[None]


def depths(v, F, names):
    """depth of each variant's box light curves (dict of (nb, nbox)): the pipeline box depth plus the depth of the
    ratio to the pipeline box, as flag_pipeline_zero.py"""
    D = P.load(v)
    A, sel = P.ratio_design(v, D)
    S = FP.spectra(v, D, FP.fits_table(v))
    wl, good = D['wlb'], D['good']
    ref_lc = D['F']['box'][sel]
    dep = {k: np.full(len(wl), np.nan) for k in names}
    err = {k: np.full(len(wl), np.nan) for k in names}
    own = {k: np.full(len(wl), np.nan) for k in names}         # the variant's own depth error (its light curve alone)
    for j in np.where(good)[0]:
        scale = S['box'][j, 0]/P.ratio_depth(ref_lc[:, j], A)[0]
        for k in names:
            if np.all(np.isfinite(F[k][sel, j])) and np.median(F[k][sel, j]) > 0:
                d, e, bt, _ = P.ratio_depth(F[k][sel, j]/ref_lc[:, j], A)
                dep[k][j] = S['box'][j, 0] + d*scale
                err[k][j] = e*bt*scale
                _, e2, bt2, _ = P.ratio_depth(F[k][sel, j], A)
                own[k][j] = e2*bt2*scale
    return dep, err, own, D, S


def soss_scores(v, wl, good, aff, dep, e, names, bc, width=38):
    """scatter about a cubic against SOSS (offset over 2.0-2.8 um), correlation with November's slope factor"""
    ref = FP.soss_reference()
    so = np.interp(wl, ref[0], ref[1])
    u = good & (wl > 2.0) & (wl < 2.8)
    K = np.load('runs/prism_multi/brainstorm/wasp39_kappa.npz')
    kap = np.full(512, np.nan)
    kap[K['wasp39_cols']] = K['wasp39_k']
    kb = np.array([np.nanmean(kap[c]) for c in bc])
    nov = good & (wl >= 0.86) & (wl < 2.06)
    lines = [f'  {"variant":{width}s} offset touched mean  0.04 um (exp)  0.2 um (exp)  r(kappa)']
    offs = {}
    for k in names:
        uk = u & np.isfinite(dep[k])
        offs[k] = np.median(dep[k][uk] - so[uk]) if uk.sum() >= 5 else np.nan
        r = dep[k] - so - offs[k]
        cells = []
        for w_ in (0.04, 0.2):
            bb = ZZ.binned(wl[nov], r[nov], e[nov], np.arange(0.86, 2.0601, w_))
            c = np.polyfit(bb[:, 0], bb[:, 1], 3, w=1/bb[:, 2])
            cells.append(f'{np.std(bb[:, 1] - np.polyval(c, bb[:, 0])):5.0f} ({np.sqrt(np.mean(bb[:, 2]**2)):3.0f})')
        m = aff & np.isfinite(kb) & np.isfinite(r)
        x = wl[m]
        ra = r[m] - np.polyval(np.polyfit(x, r[m], 3), x)
        ka = kb[m] - np.polyval(np.polyfit(x, kb[m], 3), x)
        lines.append(f'  {k:{width}s} {offs[k]:+5.0f} {np.nanmean(r[aff]):+8.0f}     {cells[0]}  {cells[1]}   '
                     f'{np.corrcoef(ra, ka)[0, 1]:+.2f}')
    return lines, offs, so


def noise_score(wl, dep, err, lo=0.86, hi=2.06):
    """November's metric (np.std about a weighted cubic of 0.04 / 0.2 um bins of depth - SOSS, offset over 2.0-2.8 um)
    with the value pure noise gives (PRISM bin error + SOSS bin error, for the bins' degrees of freedom) and chi2/dof"""
    w_, d_, e_ = FP.soss_reference()
    so, se = np.interp(wl, w_, d_), np.interp(wl, w_, e_)          # SOSS depth and error at each box
    u = np.isfinite(dep) & (wl > 2.0) & (wl < 2.8)
    r = dep - so - np.median(dep[u] - so[u])
    out = []
    for width in (0.04, 0.2):
        edges = np.arange(lo, hi + 1e-4, width)
        B = []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (wl >= a) & (wl < b) & np.isfinite(r) & np.isfinite(err) & (err > 0)
            if m.sum():
                w = 1/err[m]**2
                # the SOSS error of the bin, for the boxes in it (a 0.2 um bin may hold a single box)
                es = np.sqrt((w**2*se[m]**2).sum())/w.sum()
                B.append(((a + b)/2, (r[m]*w).sum()/w.sum(), np.sqrt(1/w.sum()), es))
        B = np.array(B)
        sig = np.hypot(B[:, 2], B[:, 3])
        c = np.polyfit(B[:, 0], B[:, 1], 3, w=1/sig)
        res = B[:, 1] - np.polyval(c, B[:, 0])
        n, dof = len(B), len(B) - 4
        out.append((np.std(res), np.sqrt(np.mean(sig**2)*dof/n), (res**2/sig**2).sum()/dof))
    return out


def fmt_score(o):
    return '   '.join(f'{s_:4.0f} ({x:3.0f}) {c:4.1f}' for s_, x, c in o)


def diag(v):
    z = np.load(P.OUT/v/'extract.npz')
    bc, Xmed = z['bc'], z['Xmed']
    assert FL.LEVELS == 'recorded'
    M, fl, _ = FPL.masks(Xmed)
    ap = apertures(Xmed)
    xb = xblocks(v)
    nb = len(xb)
    del xb
    rs = {kind: rowsums(v, kind, ap) for kind in ('curve', 'pixel 0.003')}
    beta = reset_rows(v, nb)
    flux = {}
    for kind, s in rs.items():
        for a, q in s.items():
            flux[f'zero, {a}, {kind}'] = q[:, 0]
        flux[f'gd mean, all rows, {kind}'] = (s['all rows'][:, -1] - s['all rows'][:, 0])/(Xmed.shape[0] - 1)
        flux[f'gd1, all rows, {kind}'] = s['all rows'][:, 1] - s['all rows'][:, 0]
        flux[f'from reset to last read, all rows, {kind}'] = s['all rows'][:, -1]
        if beta is not None:
            flux[f'zero, all rows, {kind}, reset level out'] = s['all rows'][:, 0] - beta.sum(1)[:, None]
            flux[f'zero, +-3 rows, {kind}, reset level out'] = s['+-3 rows'][:, 0] - \
                (beta[:, :, None]*ap['+-3 rows'][None]).sum(1)
    names = list(flux)
    D = P.load(v)
    F = {k: LV.boxes(x, bc, D['drop'], D['patch']) for k, x in flux.items()}
    dep, err, own, D, S = depths(v, F, names)
    wl, good = D['wlb'], D['good']
    aff = good & D['aff']
    e = 0.5*(S['box'][:, 1] + S['box'][:, 2])
    full = np.array([(Xmed[-1][:, c] > 45e3).any() for c in bc])          # a pixel near the limit at the last read
    clean = good & ~aff & ~full
    lines = [f'{v}: the zero group (reset to first read) as a measurement; depths from ratio light curves against the '
             f'pipeline box; {aff.sum()} touched boxes, {clean.sum()} boxes with no pixel above 45 kDN at the last read']
    if v.startswith('wasp39'):
        lines.append('depth - SOSS (offset over 2.0-2.8 um per variant), ppm; scatter about a cubic over 0.86-2.06 um')
        sl, offs, so = soss_scores(v, wl, good, aff, dep, e, names, bc, width=52)
        lines += sl
    Zl = np.array([Xmed[0][:, c].sum() for c in bc])                           # zero group per box (DN)
    lines.append('\ndepth(variant) - depth(gd mean, all rows, same response) in clean boxes, ppm, in bins of the box '
                 'zero group (median ramp, kDN): mean +- error of the mean (n)')
    edges = [0, 10e3, 20e3, 40e3, 80e3, 160e3, 1e9]
    lines.append(f'  {"variant":52s} ' + ' '.join(f'{lo/1e3:4.0f}-{hi/1e3:<4.0f}kDN      ' if hi < 1e9 else
                                                    f'{lo/1e3:4.0f}+ kDN         ' for lo, hi in zip(edges[:-1], edges[1:])))
    for k in names:
        kind = 'pixel 0.003' if 'pixel' in k else 'curve'
        d = dep[k] - dep[f'gd mean, all rows, {kind}']
        cells = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = clean & (Zl >= lo) & (Zl < hi) & np.isfinite(d)
            cells.append(f'{np.mean(d[m]):+5.0f} +- {np.std(d[m])/np.sqrt(max(m.sum() - 1, 1)):3.0f} ({m.sum():2d})'
                         if m.sum() > 1 else ' ' * 18)
        lines.append(f'  {k:52s} ' + ' '.join(cells))
    # an additive term E per box (DN) dilutes the depth by depth*E/Z: fit d = -depth*E/Z with E constant per box
    lines.append('\nadditive term implied in clean boxes: d = -depth x E/Z (E in DN per box, fit over clean boxes)')
    for k in names:
        if not k.startswith('zero'):
            continue
        kind = 'pixel 0.003' if 'pixel' in k else 'curve'
        d = dep[k] - dep[f'gd mean, all rows, {kind}']
        m = clean & np.isfinite(d)
        x = -S['box'][m, 0]/Zl[m]
        w = 1/np.maximum(err[k][m], 1)**2
        E = (w*x*d[m]).sum()/(w*x*x).sum()
        eE = 1/np.sqrt((w*x*x).sum())
        chi = (w*(d[m] - E*x)**2).sum()/max(m.sum() - 1, 1)
        lines.append(f'  {k:52s} E {E:+7.0f} +- {eE:4.0f} DN per box   chi2/dof {chi:5.2f}  (constant offset instead: '
                     f'{np.average(d[m], weights=w):+5.0f} ppm)')
    lines.append('\nper box: wl, zero group (kDN), touched, then depth - depth(gd mean, curve) for a few variants')
    show = ['zero, all rows, curve', 'zero, +-1 rows, curve', 'zero, +-3 rows, curve', 'zero, R0 > 5 kDN, curve',
            'zero, all rows, curve, reset level out', 'from reset to last read, all rows, curve']
    show = [k for k in show if k in dep]
    lines.append('     wl    Z kDN aff ' + ' '.join(f'{k.replace("zero, ", "").replace(", curve", "")[:15]:>15s}'
                                                 for k in show))
    for j in np.where(good)[0]:
        lines.append(f'  {wl[j]:.3f} {Zl[j]/1e3:7.1f}  {"*" if aff[j] else " "}  ' +
                     ' '.join(f'{dep[k][j] - dep["gd mean, all rows, curve"][j]:+15.0f}' for k in show))
    txt = '\n'.join(lines)
    print(txt)
    (P.OUT/v/'zgm_diag.txt').write_text(txt + '\n')
    np.savez(P.OUT/v/'zgm_diag.npz', wl=wl, good=good, aff=aff, clean=clean, Zl=Zl,
             **{f'dep|{k}': dep[k] for k in names}, **{f'err|{k}': err[k] for k in names})


# ------------------------------------------------------------------ the zero group in the pipeline: read weights
# Relative RMS leftover of the current best model per pixel, by the level the pixel reached (leftover_vs_level.txt,
# 112 usual-position visits, pixels with light above 4000 DN per group): how well the response is known at a level.
LEFT = np.array([[0, 0.08], [20e3, 0.08], [25e3, 0.13], [33e3, 0.20], [39e3, 0.31], [44.5e3, 0.45], [60e3, 0.45]])
KTC, SIGB = 27.0, 13.0      # zero group: reset (kTC) + read noise per integration (darks), bias offset prior (DN)


def leftover(X):
    return np.interp(X, LEFT[:, 0], LEFT[:, 1])/100


def zero_ratio(Xmed):
    """the zero group's charge against a group difference's, column sums of columns that stay below 30 kDN"""
    Y = SF.resp(SF.TH_M2, Xmed.astype(float))
    zc, gc = Y[0].sum(0), (Y[1] - Y[0]).sum(0)
    m = (Xmed[1].max(0) < 30e3) & (gc > 2e3)
    return float(np.median(zc[m]/gc[m]))


def read_weights(Xmed, flag, nint, a, scale=1.0, sigb=SIGB):
    """normalised weights (K+1, R, C) of each pixel's zero group (k = 0) and group differences, from the median ramp:
    the inverse of each read's visit-level variance, noise/nint + (scale x leftover(top level) x charge)^2, plus the
    bias offset's prior variance for the zero group. Flagged group differences get none."""
    Y = SF.resp(SF.TH_M2, Xmed.astype(float))
    G = np.diff(Y, axis=0)
    K = G.shape[0]
    var = np.empty((K + 1,) + Y.shape[1:])
    var[0] = ((KTC**2 + Y[0].clip(0))/nint + (scale*leftover(Xmed[0])*Y[0])**2 + sigb**2)/a**2
    for k in range(K):
        var[k + 1] = (2*FPL.RN**2 + G[k].clip(0))/nint + (scale*leftover(Xmed[k + 1])*G[k])**2
    var[1:][flag] = np.inf
    w = 1/np.maximum(var, 1e-6)
    return w/w.sum(0)


def inherit(om, R0, flag, sources=None):
    """each pixel takes the read weights of the brightest pixel (median-ramp zero group) within +-2 rows and +-1
    column, without its own flagged group differences: pixels that exchange charge are measured over the same reads,
    as the grow 5x3 flags do. sources (R, C) bool: only these pixels pass their weights on (the pixels flagged by their
    own level, so the shared region is the grow 5x3 region); pixels with no source nearby keep their own weights"""
    R, C = R0.shape
    off = [(dr, dc) for dr in range(-2, 3) for dc in range(-1, 2)]
    if sources is not None:
        R0 = np.where(sources, R0 + 1e9, R0)          # a source always wins; without one the pixel itself wins below
    pad = np.pad(R0, ((2, 2), (1, 1)), constant_values=-np.inf)
    j = np.argmax(np.stack([pad[2 + dr:2 + dr + R, 1 + dc:1 + dc + C] for dr, dc in off]), 0)
    rr = np.arange(R)[:, None] + np.array([o[0] for o in off])[j]
    cc = np.arange(C)[None] + np.array([o[1] for o in off])[j]
    if sources is not None:                            # no source within reach: own weights
        own = ~sources[rr, cc]
        rr = np.where(own, np.arange(R)[:, None], rr)
        cc = np.where(own, np.arange(C)[None], cc)
    out = om[:, rr, cc].copy()
    out[1:][flag] = 0
    s = out.sum(0)
    return np.where(s > 0, out/np.where(s > 0, s, 1), om)


def combine(v):
    """box fluxes with each pixel's rate a weighted mean of its zero group and group differences (curve + flows, the
    pipeline's corrected group differences of the saved columns), against the pipeline new step"""
    z = np.load(P.OUT/v/'extract.npz')
    bc, Xmed = z['bc'], z['Xmed'].astype(float)
    nint = int(json.loads(str(z['header']))['NINTS'])
    q = np.load(P.OUT/v/'extract_dy.npz')
    cols, dY = q['cols'], q['dY']
    M, fl, _ = FPL.masks(Xmed)
    flag = M['grow']
    a = zero_ratio(Xmed)
    X = np.asarray(xblocks(v)[..., cols], dtype=np.float32)            # (nb, ng, 24, ncol)
    beta = reset_rows(v, len(X))
    fpa, fcap = PX.fpix('0.003')
    Y0c = SF.resp(SF.TH_M2, X[:, 0])
    fp = lambda X_: PX.resp_pix(X_, fpa[:, cols], fcap[:, cols]) - SF.resp(SF.TH_M2, X_)
    dfp = np.diff(fp(X), axis=1)                                       # per-pixel correction of the group differences
    Z = {'curve': Y0c, 'pixel': Y0c + fp(X[:, :1])[:, 0]}
    G = {'curve': dY, 'pixel': dY + dfp}
    del dfp
    W = {}
    for sc in (0.5, 1.0, 2.0):
        om = read_weights(Xmed, flag, nint, a, sc)
        W[f'scale {sc:g}, inherited'] = inherit(om, Xmed[0], flag)
        if sc == 1.0:
            W['scale 1, own'] = om
            W['scale 1, from sources'] = inherit(om, Xmed[0], flag, fl.any(0))
    keep = ~flag
    keep[0] |= ~keep.any(0)
    ctl = np.concatenate([np.zeros((1,) + keep.shape[1:]), keep/keep.sum(0)])     # the pipeline's rates
    W['control: pipeline grow weights'] = ctl
    base = z['flux|grow'].astype(float)
    flux, info = {}, {}
    for wn, om in W.items():
        for resp in ('pixel', 'curve'):
            if resp == 'curve' and not wn.startswith('scale 1, i') and not wn.startswith('control'):
                continue
            o = om[..., cols]
            Gk = np.where(o[1:][None] > 0, G[resp], 0)
            rate = (o[0][None]*Z[resp]/a + (o[1:][None]*Gk).sum(1))
            f = base.copy()
            f[:, cols] = rate.sum(1)
            name = f'{wn}, {resp}'
            flux[name] = f
            if beta is not None and wn in ('scale 1, inherited', 'scale 1, from sources'):
                rb = rate - o[0][None]*beta[:, :, None]/a
                fb = base.copy()
                fb[:, cols] = rb.sum(1)
                flux[name + ', reset level out'] = fb
            info[name] = o
    names = list(flux)
    D = P.load(v)
    F = {k: LV.boxes(x, bc, D['drop'], D['patch']) for k, x in flux.items()}
    F['pipeline new step'] = D['F']['grow']
    names.append('pipeline new step')
    dep, err, own, D, S = depths(v, F, names)
    wl, good = D['wlb'], D['good']
    aff = good & D['aff']
    inside = good & np.isin(bc, cols).all(1)
    e = 0.5*(S['box'][:, 1] + S['box'][:, 2])
    lines = [f'{v}: each pixel\'s rate = weighted mean of its zero group (/{a:.4f}, the column-sum ratio to a group '
             f'difference) and its unflagged group differences (grow 5x3 flags; curve + flows; "pixel": + each pixel\'s '
             f'f_p, prior 0.003); weights from the visit-level variance with the response leftover by level x scale; '
             f'columns {cols[0]}-{cols[-1]}, pipeline elsewhere']
    om1 = W['scale 1, inherited']
    lines.append('weight of the zero group, light-weighted per touched box (scale 1, inherited): ' + ' '.join(
        f'{(om1[0][:, c]*Xmed[0][:, c]).sum()/Xmed[0][:, c].sum():.2f}' for c in bc[aff][:, 1]))
    if v.startswith('wasp39'):
        lines.append('depth - SOSS (offset over 2.0-2.8 um per variant), ppm; scatter about a cubic over 0.86-2.06 um')
        sl, offs, so = soss_scores(v, wl, good, aff, dep, e, names, bc, width=56)
        lines += sl
        lines.append('\nNovember metric with the noise it expects (own depth errors + SOSS errors) and chi2/dof:')
        lines.append(f'  {"variant":56s} 0.04 um (noise) chi2   0.2 um (noise) chi2')
        for k in names:
            lines.append(f'  {k:56s} ' + fmt_score(noise_score(wl, dep[k], own[k])))
    lines.append(f'\ndepth(variant) - depth(pipeline new step), ppm: touched boxes mean (rms); boxes inside the saved '
                 f'columns, untouched: mean (rms); median error x beta of the variant (touched)')
    for k in names:
        d = dep[k] - dep['pipeline new step']
        un = inside & ~aff
        lines.append(f'  {k:56s} {np.nanmean(d[aff]):+6.0f} ({np.nanstd(d[aff]):4.0f})   {np.nanmean(d[un]):+6.0f} '
                     f'({np.nanstd(d[un]):4.0f})   {np.nanmedian(err[k][aff]):4.0f}')
    lines.append('\nper touched box, depth - depth(pipeline new step), ppm')
    sh = [k for k in names if k.endswith('inherited, pixel') or k.startswith('control') or 'own' in k]
    lines.append('     wl  ' + ' '.join(f'{k[:20]:>20s}' for k in sh))
    for j in np.where(aff)[0]:
        lines.append(f'  {wl[j]:.3f} ' + ' '.join(f'{dep[k][j] - dep["pipeline new step"][j]:+20.0f}' for k in sh))
    txt = '\n'.join(lines)
    print(txt)
    (P.OUT/v/'zgm_combine.txt').write_text(txt + '\n')
    np.savez(P.OUT/v/'zgm_combine.npz', wl=wl, good=good, aff=aff, a=a, **{f'dep|{k}': dep[k] for k in names},
             **{f'err|{k}': err[k] for k in names}, **{f'own|{k}': own[k] for k in names}, om=om1)


def scheme(v, scale=1.0):
    """the zero-group scheme for the pipeline's fits: in the saved columns each pixel's rate is the weighted mean of its
    zero group (each pixel's own response f_p, the rows' reset level out where measured) and its unflagged group
    differences (curve + flows + f_p), weights from how well each read is known (scale 1); pixels within +-2 rows and
    +-1 column of a flagged pixel (the grow 5x3 region) take its weights; the pipeline new step elsewhere (its boxes are clean there: little weight would go to the zero group).
    Writes zero_scheme.npz, read by flag_pipeline_fit.load as scheme 'zero'."""
    z = np.load(P.OUT/v/'extract.npz')
    Xmed = z['Xmed'].astype(float)
    nint = int(json.loads(str(z['header']))['NINTS'])
    q = np.load(P.OUT/v/'extract_dy.npz')
    cols, dY = q['cols'], q['dY']
    M, fl, _ = FPL.masks(Xmed)
    flag = M['grow']
    a = zero_ratio(Xmed)
    om = inherit(read_weights(Xmed, flag, nint, a, scale), Xmed[0], flag, fl.any(0))
    X = np.asarray(xblocks(v)[..., cols], dtype=np.float32)
    fpa, fcap = PX.fpix('0.003')
    Y = PX.resp_pix(X, fpa[:, cols], fcap[:, cols])
    G = dY + np.diff(Y - SF.resp(SF.TH_M2, X), axis=1)               # pipeline group differences + f_p
    Z = Y[:, 0]
    del Y, X
    beta = reset_rows(v, len(Z))
    if beta is not None:
        Z = Z - beta[:, :, None]
    o = om[..., cols]
    rate = o[0][None]*Z/a + (o[1:][None]*np.where(o[1:][None] > 0, G, 0)).sum(1)
    flux = z['flux|grow'].astype(float)
    flux[:, cols] = rate.sum(1)
    lit = Xmed[0] > 0
    wz = np.array([(om[0][:, c]*Xmed[0][:, c]*lit[:, c]).sum()/max((Xmed[0][:, c]*lit[:, c]).sum(), 1) for c in range(512)])
    np.savez(P.OUT/v/'zero_scheme.npz', flux=flux.astype(np.float32), var=z['var|grow'], cols=cols, om=om.astype(np.float32),
             a=a, scale=scale, reset=beta is not None, wzero=wz)
    f = P.OUT/v/'spec_fits.npz'                       # fits of an earlier zero scheme are stale now
    if f.exists():
        fits = dict(np.load(f, allow_pickle=True)['fits'].item())
        stale = [k for k in fits if k.startswith('zero|')]
        if stale:
            np.savez(f, fits=np.array({k: x for k, x in fits.items() if not k.startswith('zero|')}, dtype=object))
            print(f'{v}: {len(stale)} fits of the earlier zero scheme removed from spec_fits.npz')
    out = np.setdiff1d(np.where(Xmed[0].max(0) > 2e3)[0], cols)
    print(f'{v}: zero scheme written for columns {cols[0]}-{cols[-1]}; a = {a:.4f}; rows\' reset level '
          f'{"out" if beta is not None else "not measured (left in)"}; light-weighted zero-group weight: saved columns '
          f'median {np.median(wz[cols]):.2f} (max {wz[cols].max():.2f}), lit columns outside them max '
          f'{wz[out].max() if len(out) else 0:.2f}')


def chi_scales(wl, dep, err, lo=0.86, hi=2.06):
    """depth - SOSS (offset over 2.0-2.8 um) about a weighted cubic, chi2/dof (dof) with PRISM + SOSS errors, for 0.04 um
    bins and 0.1 / 0.2 um bins at two phases each (a 0.2 um bin over 0.86-2.06 um leaves 1-2 degrees of freedom)"""
    w_, d_, e_ = FP.soss_reference()
    so, se = np.interp(wl, w_, d_), np.interp(wl, w_, e_)
    u = np.isfinite(dep) & (wl > 2.0) & (wl < 2.8)
    r = dep - so - np.median(dep[u] - so[u])
    out = []
    for width, ph in ((0.04, 0), (0.1, 0), (0.1, 0.05), (0.2, 0), (0.2, 0.1)):
        B = []
        edges = np.arange(lo + ph, hi + 1e-4, width)
        for a, b in zip(edges[:-1], edges[1:]):
            m = (wl >= a) & (wl < b) & np.isfinite(r) & np.isfinite(err) & (err > 0)
            if m.sum():
                w = 1/err[m]**2
                B.append(((a + b)/2, (r[m]*w).sum()/w.sum(), np.sqrt(1/w.sum()), np.sqrt((w**2*se[m]**2).sum())/w.sum()))
        B = np.array(B)
        sig = np.hypot(B[:, 2], B[:, 3])
        c = np.polyfit(B[:, 0], B[:, 1], 3, w=1/sig)
        res = B[:, 1] - np.polyval(c, B[:, 0])
        out.append(((res**2/sig**2).sum()/(len(B) - 4), len(B) - 4))
    return out


def compare(v):
    """emcee depths of the zero-group scheme against the pipeline's two steps; SOSS for WASP-39; figure"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    D = P.load(v)
    fits = FP.fits_table(v)
    S = FP.spectra(v, D, fits)
    nb = len(D['wlb'])
    zs = np.load(P.OUT/v/'zero_scheme.npz')
    inside = D['good'] & np.isin(D['bc'], zs['cols']).all(1)
    dz = np.full((nb, 3), np.nan)
    for j in range(nb):
        k = f'zero|{j}' if inside[j] else (f'grow|{j}' if D['aff'][j] else f'box|{j}')
        if k in fits:
            dz[j] = fits[k]['depth']
    S['zero'] = dz
    wl, good, bc = D['wlb'], D['good'], D['bc']
    aff = good & D['aff']
    e = {s_: 0.5*(S[s_][:, 1] + S[s_][:, 2]) for s_ in S}
    lab = {'box': 'current step (box flags)', 'grow': 'new step (per-pixel flags, grow 5x3)',
           'zero': 'new step + zero group (weighted reads)'}
    lines = [f'{v}: emcee depths; zero-group scheme in columns {zs["cols"][0]}-{zs["cols"][-1]} ({inside.sum()} boxes, '
             f'{(inside & aff).sum()} touched); rows\' reset level {"out" if zs["reset"] else "not measured"}']
    un = inside & ~aff
    d = S['zero'][:, 0] - S['grow'][:, 0]
    lines.append(f'zero - new step: touched boxes mean {np.nanmean(d[aff]):+.0f} ppm (rms {np.nanstd(d[aff]):.0f}); '
                 f'untouched boxes inside the columns mean {np.nanmean(d[un]):+.0f} (rms {np.nanstd(d[un]):.0f}); '
                 f'error ratio zero / new step: touched median {np.nanmedian(e["zero"][aff]/e["grow"][aff]):.3f}, '
                 f'untouched inside {np.nanmedian(e["zero"][un]/e["grow"][un]):.3f}')
    if v.startswith('wasp39'):
        lines.append('\nagainst SOSS (offset over 2.0-2.8 um), 0.86-2.06 um: November metric, std (noise) chi2/dof at 0.04 / '
                     '0.2 um; chi2/dof at 0.04 um | 0.1 um (two phases) | 0.2 um (two phases); r with November\'s factor')
        rows = [(lab[s_], wl, S[s_][:, 0], e[s_]) for s_ in ('box', 'grow', 'zero')]
        for f in ('e1m_lt40', 'e1m_lt50', 'e1_lamp_reset_lt40kDN', 'e1_lamp_reset_lt50kDN'):
            q = np.load(f'runs/prism_multi/brainstorm/{f}.npz', allow_pickle=True)
            dd, ee = q['depth'], q['error']
            if np.nanmedian(dd) < 1:
                dd, ee = dd*1e6, ee*1e6
            rows.append((f'November {f}' + (' (slope factor)' if f.startswith('e1m') else ' (no factor)'),
                         q['centres'], dd, ee))
        for name, w0, dd, ee in rows:
            ns = noise_score(w0, dd, ee)
            cs = chi_scales(w0, dd, ee)
            rk = ''
            if not name.startswith('November'):
                s_ = [k for k, l_ in lab.items() if l_ == name][0]
                rk = soss_scores(v, wl, good, aff, {s_: S[s_][:, 0]}, e[s_], [s_], bc)[0][1].split()[-1]
            lines.append(f'  {name:48s} {ns[0][0]:4.0f} ({ns[0][1]:3.0f}) {ns[0][2]:4.1f}  {ns[1][0]:4.0f} ({ns[1][1]:3.0f}) '
                         f'{ns[1][2]:4.1f}   ' + ' '.join(f'{c:4.1f}' for c, _ in cs) + f'   {rk}')
    lines.append('\nper box inside the zero-scheme columns: wl, touched, depth new step, depth zero scheme (ppm, +- mean '
                 'error), difference')
    for j in np.where(inside)[0]:
        lines.append(f'  {wl[j]:.3f} {"*" if aff[j] else " "} {S["grow"][j, 0]:8.0f} +- {e["grow"][j]:4.0f}  '
                     f'{S["zero"][j, 0]:8.0f} +- {e["zero"][j]:4.0f}  {d[j]:+6.0f}')
    txt = '\n'.join(lines)
    print(txt)
    (P.OUT/v/'zgm_compare.txt').write_text(txt + '\n')
    np.savez(P.OUT/v/'zgm_compare.npz', wl=wl, good=good, aff=aff, inside=inside,
             **{f'depth|{s_}': S[s_] for s_ in S})
    # figure
    col = {'box': FP.COL['box'], 'grow': FP.COL['grow'], 'zero': '#009E73'}
    show = ('grow', 'zero')
    if v.startswith('wasp39'):
        w_, d_, e_ = FP.soss_reference()
        fig, axs = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw=dict(height_ratios=(2.2, 1.6)))
        u = good & (wl > 2.0) & (wl < 2.8)
        for k, s_ in enumerate(show):
            off = np.nanmedian(S[s_][u, 0] - np.interp(wl[u], w_, d_))
            m = good & (wl < 2.25)
            axs[0].errorbar(wl[m] + 0.004*(k - 0.5), S[s_][m, 0] - off, yerr=e[s_][m], fmt='o', ms=2.6, lw=0.7,
                            color=col[s_], label=lab[s_])
            r = S[s_][:, 0] - off - np.interp(wl, w_, d_)
            axs[1].errorbar(wl[m] + 0.004*(k - 0.5), r[m], yerr=np.hypot(e[s_][m], np.interp(wl[m], w_, e_)), fmt='o',
                            ms=2.6, lw=0.7, color=col[s_], label=lab[s_])
        mm = w_ < 2.25
        axs[0].plot(w_[mm], d_[mm], '-', color='0.2', lw=1.0, label='NIRISS SOSS (through the PRISM line profile)')
        axs[0].fill_between(w_[mm], d_[mm] - e_[mm], d_[mm] + e_[mm], color='0.6', alpha=0.35, lw=0)
        axs[1].axhline(0, color='0.3', lw=0.8)
        for ax in axs:
            ax.axvspan(wl[aff].min() - 0.02, wl[aff].max() + 0.02, color='0.85', alpha=0.4, lw=0, zorder=0)
        axs[0].set_ylabel('transit depth (ppm), offset to SOSS over 2.0-2.8 um')
        axs[1].set_ylabel('PRISM - SOSS (ppm)')
        axs[1].set_xlabel('wavelength (um); shaded: boxes with a flagged pixel')
        axs[0].legend(fontsize=8, loc='upper right')
        axs[0].set_title('WASP-39 b: the zero group in the rates against NIRISS SOSS')
    else:
        fig, axs = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, gridspec_kw=dict(height_ratios=(2.0, 1.4)))
        m = inside
        for k, s_ in enumerate(show):
            axs[0].errorbar(wl[m] + 0.004*(k - 0.5), S[s_][m, 0], yerr=e[s_][m], fmt='o', ms=2.8, lw=0.7, color=col[s_],
                            label=lab[s_])
        axs[1].errorbar(wl[m], d[m], yerr=np.abs(e['zero'][m]**2 - e['grow'][m]**2)**0.5, fmt='o', ms=3,
                        color=col['zero'], label='zero - new step (error: quadrature difference of the two)')
        axs[1].axhline(0, color='0.3', lw=0.8)
        for ax in axs:
            ax.axvspan(wl[aff].min() - 0.02, wl[aff].max() + 0.02, color='0.85', alpha=0.4, lw=0, zorder=0)
        axs[0].set_ylabel('transit depth (ppm)')
        axs[1].set_ylabel('difference (ppm)')
        axs[1].set_xlabel('wavelength (um); shaded: boxes with a flagged pixel')
        axs[0].legend(fontsize=8)
        axs[1].legend(fontsize=8)
        axs[0].set_title(f'{v}: the zero group in the rates, boxes in columns {zs["cols"][0]}-{zs["cols"][-1]}')
    fig.tight_layout()
    fig.savefig(P.OUT/v/'zgm_compare.png', dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    stage, visit = sys.argv[1], sys.argv[2]
    {'diag': diag, 'combine': combine, 'scheme': scheme, 'compare': compare}[stage](visit)
