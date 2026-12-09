"""Does the physical model predict how the counts of each group change in transit?

A transit dims the light of every pixel by the same fraction D. A model of the ramp predicts, for
each group, how much the counts gained in that group drop: dG_g = D * R_g, with R_g the model's
derivative. From the data, the drop of the counts gained in group g (in transit against out of
transit, summed over the rows of a column) divided by R_g is an estimate of D from that group
alone. If the model's response is right, all groups give the same D; the spread between groups is
the depth error the model would leave. Nothing here was fitted to the transits.

Two models: the physical model of a pixel_phys.py run, and the lamp curve alone (each pixel fills
at its own light, no exchange of charge).
  python prism_multi/pixel_transit_response.py <phys tag> <run args of that tag ...>   (from validation/)
Output: runs/prism_multi/pixel/transit_response_<tag>.txt and .npz
"""

import glob
import sys
from pathlib import Path

import numpy as np

TAG, RUNARGS = sys.argv[1], sys.argv[2:]
OUT = Path('runs/prism_multi/pixel')
z = np.load(OUT/f'phys_{TAG}.npz')

sys.argv = ['pixel_phys.py', '_resp', '0'] + RUNARGS
src = open('prism_multi/pixel_phys.py').read().split('# ---------------------------------------------------------------- fit')[0]
P = {'__name__': 'pp', '__file__': 'prism_multi/pixel_phys.py'}
exec(compile(src, 'prism_multi/pixel_phys.py', 'exec'), P)
jnp, predict, readout, params = P['jnp'], P['predict'], P['readout'], P['params']
rows, cols, NR, NC = P['rows'], P['cols'], P['NR'], P['NC']
x, h, wq = z['x'], jnp.asarray(z['h']), z['wq']
FGT = float(next(ln.rsplit('first group ', 1)[1].split()[0] for ln in open(OUT/f'phys_{TAG}.log')
                 if 'held-out' in ln and 'first group' in ln))

VIS = {'trappist1a': 'trappist1_1331o001', 'trappist1b': 'trappist1_1331o002',
       'trappist1c': 'trappist1_1331o003', 'trappist1d': 'trappist1_1331o104', 'wasp39': 'wasp39'}
RSEL = (rows >= 11) & (rows <= 19)


def gains(A, axis=0):
    return np.diff(np.concatenate([np.zeros_like(np.take(A, [0], axis)), A], axis), axis=axis)


def model_gains(k, depth):
    """Counts gained per group for the visit's light dimmed by depth: physical, lamp only."""
    if k in P['idx']:
        lam = np.exp(x[slice(*P['idx'][k])].reshape(NR, NC))
        w, fg = wq, float(z['fg'][list(P['TRAIN']).index(k)])
    else:
        lam, w, fg = z['test_light'], z['test_wq'], (FGT - 1)*100
    ng = P['REC'][k].shape[0]
    S, _, _ = predict(jnp.asarray(lam*(1 - depth)), jnp.asarray(w), h, fg, ng)
    lamL = np.asarray(P['LAMP'](P['REC'][k][0]))*(1 - depth)       # light from the first group alone
    Nsat = P['W0'] + 1e3*w
    NL = np.minimum(np.arange(1, ng + 1)[:, None, None]*lamL, Nsat)
    SL = readout(jnp.asarray(NL), jnp.asarray(Nsat), params(h)['a'])
    return gains(np.asarray(S)), gains(np.asarray(SL))


def amp(y, t, box, use):
    """Drop in transit of each series in y (n, ...): least squares with a line in time; and its error."""
    A = np.stack([np.ones(use.sum()), t[use] - t[use].mean(), box[use].astype(float)], 1)
    Y = y[use].reshape(use.sum(), -1)
    c, *_ = np.linalg.lstsq(A, Y, rcond=None)
    res = Y - A @ c
    s2 = (res**2).sum(0)/(len(A) - 3)
    e = np.sqrt(s2*np.linalg.inv(A.T @ A)[2, 2])
    return -c[2].reshape(y.shape[1:]), e.reshape(y.shape[1:]), c[0].reshape(y.shape[1:])


lines, save = [], {}


def log(s):
    print(s, flush=True)
    lines.append(s)


for k, name in VIS.items():
    fs = sorted(glob.glob(f'runs/prism_multi/reduced/ramps_{name}_*.npz')) or sorted(glob.glob(f'runs/prism_multi/ramps_{name}_*.npz'))
    R, T, RALL, PKALL = [], [], [], []
    for f in fs:
        zz = np.load(f)
        jc = np.isin(zz['cols'], cols)
        assert (zz['rows'] == rows).all()
        A = zz['ramps'].astype(float)
        for rr, cc in P['C'].HOT:                # as in pixel_phys.py
            if rr in rows and cc in zz['cols']:
                i, j = list(rows).index(rr), list(zz['cols']).index(cc)
                A[:, :, i, j] = 0.5*(A[:, :, i, j - 1] + A[:, :, i, j + 1])
        R.append(A[..., jc])
        RALL.append(A[:, :, RSEL].sum(2))
        PKALL.append(A[:, 0].max(1))
        T.append(zz['mid_time'])
    R, T, RA = np.concatenate(R), np.concatenate(T), np.concatenate(RALL)
    G = gains(R, 1)                              # (blocks, groups, rows, cols)
    ng = G.shape[1]
    # in and out of transit by time alone (contacts from the smoothed light curve of the last read),
    # so that the noise of no group enters the selection
    w1 = R[:, -1][:, RSEL].sum((1, 2))
    w1 = w1/np.median(w1)
    sm = np.array([np.median(w1[max(i - 6, 0):i + 7]) for i in range(len(w1))])
    lo = np.percentile(sm, 3)
    out0 = sm > 1 - 0.15*(1 - lo)
    f1 = sm/np.polyval(np.polyfit(T[out0], sm[out0], 1), T)
    d1 = 1 - np.percentile(f1, 4)
    deep, shallow = np.where(f1 < 1 - 0.9*d1)[0], np.where(f1 < 1 - 0.1*d1)[0]
    tc, dur = 0.5*(T[deep[0]] + T[deep[-1]]), T[deep[-1]] - T[deep[0]]
    inn = np.abs(T - tc) < 0.45*dur
    out = ((T < T[shallow[0]] - 0.1*dur) | (T > T[shallow[-1]] + 0.1*dur)) & (np.abs(T - tc) < 3.0*dur)
    use = inn | out
    log(f'\n{k} ({name}): {inn.sum()} blocks of 20 integrations in transit, {out.sum()} out; '
        f'first-group depth of the counts {d1*1e6:.0f} ppm')
    D0 = d1
    for _ in range(2):                           # model derivative at the measured depth
        g0, l0 = model_gains(k, 0.)
        g1, l1 = model_gains(k, D0)
        Rp, Rl = (g0 - g1)/D0, (l0 - l1)/D0      # counts lost per unit depth
        ya = G[:, :, RSEL].sum((2, 3))           # all columns: (blocks, groups)
        a, e, lev = amp(ya, T, inn, use)
        D0 = float(a[0]/Rp[0][RSEL].sum())
    # ---- all columns together
    rp, rl = Rp[:, RSEL].sum((1, 2)), Rl[:, RSEL].sum((1, 2))
    mod0 = g0[:, RSEL].sum((1, 2))
    log('  all 36 columns, rows 11-19; per group: counts gained (kDN per column), fraction of them lost in transit (ppm),')
    log('  and the depth each group gives through the model (ppm)')
    log('    group   gained   raw drop        model R/gain   depth, physical      depth, lamp only')
    for g in range(ng):
        log(f'      {g + 1}    {lev[g]/NC/1e3:6.2f}   {a[g]/lev[g]*1e6:6.0f} +- {e[g]/lev[g]*1e6:3.0f}      {rp[g]/mod0[g]:5.3f}        '
            f'{a[g]/rp[g]*1e6:6.0f} +- {e[g]/rp[g]*1e6:3.0f}        {a[g]/rl[g]*1e6:6.0f} +- {e[g]/rl[g]*1e6:3.0f}')
    dp, ep = a/rp*1e6, e/rp*1e6
    wts = 1/ep**2
    log(f'    physical, groups weighted by their errors: {np.sum(wts*dp)/wts.sum():.0f} +- {wts.sum()**-0.5:.0f} ppm; '
        f'chi2 of "one depth for all groups" {np.sum(wts*(dp - np.sum(wts*dp)/wts.sum())**2):.1f} for {ng - 1} dof')
    # cumulative: depth from the counts after n groups (what a ramp fit to n groups sees)
    yc = R[:, :, RSEL].sum((2, 3))
    ac, ec, _ = amp(yc, T, inn, use)
    log('    depth from the counts after n groups, physical | lamp only: '
        + '  '.join(f'{ac[g]/rp[:g + 1].sum()*1e6:.0f}+-{ec[g]/rp[:g + 1].sum()*1e6:.0f} | {ac[g]/rl[:g + 1].sum()*1e6:.0f}'
                    for g in range(ng)))
    # ---- column by column: depth of group g minus depth of group 1
    yc_ = G[:, :, RSEL].sum(2)                   # (blocks, groups, cols)
    a2, e2, _ = amp(yc_, T, inn, use)
    dcp, dcl = a2/Rp[:, RSEL].sum(1)*1e6, a2/Rl[:, RSEL].sum(1)*1e6
    ecp = e2/Rp[:, RSEL].sum(1)*1e6
    peak = np.median(R[out], 0).max(1)           # (groups, cols): brightest pixel of the column
    log('  column by column: depth of group g minus depth of groups 1-2 of the same column (ppm); median, and scatter (1.48 MAD) over columns | median error of one column')
    ref = (dcp[0]/ecp[0]**2 + dcp[1]/ecp[1]**2)/(1/ecp[0]**2 + 1/ecp[1]**2)
    refl = 0.5*(dcl[0] + dcl[1])
    for g in range(2, ng):
        d = dcp[g] - ref
        dl = dcl[g] - refl
        for lab, sel in (('brightest pixel < 40 kDN', peak[g] < 4e4), ('40-53 kDN', (peak[g] >= 4e4) & (peak[g] < 5.3e4)),
                         ('> 53 kDN', peak[g] >= 5.3e4)):
            if sel.sum() >= 3:
                log(f'    group {g + 1}, {lab:24s} ({sel.sum():2d} columns): physical {np.median(d[sel]):+6.0f}, scatter '
                    f'{1.4826*np.median(np.abs(d[sel] - np.median(d[sel]))):5.0f} | {np.median(ecp[g][sel]):4.0f};   lamp only {np.median(dl[sel]):+6.0f}')
    # ---- no model: all columns of the subarray, by the first-group counts of the brightest pixel
    GA = gains(RA, 1)                            # (blocks, groups, all columns), rows 11-19 summed
    pk = np.median(np.concatenate(PKALL)[out], 0)
    log('  no model, all columns, by the brightest pixel in group 1: fraction of the counts gained lost in transit (ppm), groups 1-5; then group 1 minus group 2')
    for lo_, hi_ in ((0.3e3, 1e3), (1e3, 2e3), (2e3, 4e3), (4e3, 8e3), (8e3, 3e4)):
        sel = (pk >= lo_) & (pk < hi_) & np.isfinite(pk)
        if sel.sum() < 3:
            continue
        aa, ee, ll = amp(GA[:, :, sel].sum(2), T, inn, use)
        ad, ed, _ = amp((GA[:, 0, sel].sum(1)/ll[0] - GA[:, 1, sel].sum(1)/ll[1])[:, None], T, inn, use)
        log(f'    {lo_/1e3:4.1f}-{hi_/1e3:4.1f} kDN ({sel.sum():3d} columns): ' + ' '.join(f'{x/l*1e6:6.0f}+-{e_/l*1e6:3.0f}' for x, e_, l in zip(aa, ee, ll))
            + f'   | {ad[0]*1e6:+5.0f}+-{ed[0]*1e6:3.0f}')
    save[k] = dict(a=a, e=e, lev=lev, rp=rp, rl=rl, a2=a2, e2=e2, Rp=Rp[:, RSEL].sum(1), Rl=Rl[:, RSEL].sum(1), peak=peak)

(OUT/f'transit_response_{TAG}.txt').write_text('\n'.join(lines) + '\n')
np.savez(OUT/f'transit_response_{TAG}.npz', cols=cols, **{f'{k}_{q}': v for k, d in save.items() for q, v in d.items()})
