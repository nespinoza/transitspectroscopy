"""Near-fill transit test with pixel weights instead of flat box sums.

transit_test_nearfill.py sums 3-column boxes with equal weights, so a conserving row-to-row spill cancels. Here each
box's group difference k is the weighted sum sum_p w_p dQ_pk over its 24 x 3 pixels, with weights fixed in time from
the box's median-ramp profile P_p (mean linearised group difference):
  horne    w = P/(P + 2 RN^2)     optimal weights (photon + read noise)
  profile  w = P                  profile weighting with a flat variance (weights the core most)
each with the pixel-level 50 kDN curve (fill_onset.py filled, '+ onset rows + cols', fitted without TRAPPIST-1/WASP-39),
with and without removing the fitted spill onset (dQ_p minus the charge the onset moves in / out of p, from the
group difference's end levels and F ~ dQ). 'box' = equal weights, as before. Same boxes, ceilings and depth fit as
transit_test_nearfill.py.
  python prism_multi/transit_test_weighted.py   (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/transit_test_weighted.txt
"""
import glob

import numpy as np

import fill_onset as FO
import flow_law as FL
import joint_depletion as JD
import transit_test_bestmodel as TB
import transit_test_nearfill as TN

OUT = TB.OUT
TH = np.load(OUT/'fill_onset_filled.npz')['50000|+ onset rows + cols|train']
CUR = TH[:6]
NAMES = ['box', 'horne', 'horne+spill', 'profile', 'profile+spill']
CEIL = [45e3, 50e3]
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def resp(X):
    return X*(1 + TB.curve(CUR, X))


def unspill(dQ, X):
    """dQ (..., 4, 24, 512), X (..., 5, 24, 512): remove the fitted onset transfer."""
    out = dQ.copy()
    for (dr, dc), C in (((1, 0), FO.C_OR), ((0, 1), FO.C_OC)):
        g = np.maximum(X - FO.X0, 0)/FO.XW
        for m, b in zip((1, 2, 3), TH[C]):
            s = 0.5*(g[..., 1:, :, :]**m + g[..., :-1, :, :]**m)*dQ
            out -= b*(FL.shift(s, dr, dc) + FL.shift(s, -dr, -dc) - 2*s)
    return out


def series(v, vf):
    Xmed, _ = FL.levels(v, vf)
    bad = TB.bad_mask(Xmed)
    lit = np.where((Xmed[1] - Xmed[0]).sum(0) > 300)[0]
    bc = TB.box_cols(max(lit.min(), 16), min(lit.max(), 500))
    colmax = Xmed.max(1)
    nbmax = np.maximum(np.maximum(colmax, np.roll(colmax, 1, -1)), np.roll(colmax, -1, -1))
    bmax = nbmax[:, bc].max(-1)
    P = np.diff(resp(TB.fix(Xmed, bad)), axis=0).mean(0)                # (24, 512) profile, DN per group
    P = np.maximum(P, 0)
    W = {'box': np.ones_like(P), 'horne': P/(P + 2*JD.RN**2), 'profile': P}
    L = {n: [] for n in NAMES}
    tt = []
    for i, f in enumerate(sorted(glob.glob(f'runs/prism_multi/full/full_{v}_*-seg*.npz'))):
        z = np.load(f)
        R = (z['blk'] - z['bgblk'][:, :, None])[:, :, FL.RW]
        sl = slice(TB.SKIP, None) if i == 0 else slice(None)
        R = R[sl]
        X = TB.fix(R - R[:, :1] + (R[:, 1:2] - R[:, :1]), bad[None, None])
        del R
        dQ = np.diff(resp(X), axis=1)
        dS = unspill(dQ, X)
        for n in NAMES:
            w = W[n.split('+')[0]]
            d = dS if n.endswith('spill') else dQ
            L[n].append((d*w).sum(2)[..., bc].sum(-1))                  # (nb, 4, B)
        tt.append(z['mid_time'][sl])
        del X, dQ, dS
    t = (np.concatenate(tt) - np.concatenate(tt)[0])*24
    return t, {n: np.concatenate(L[n]) for n in NAMES}, bmax


def main():
    vf = FL.visit_files()
    res = {}
    for v in TB.VISITS:
        t, L, bmax = series(v, vf)
        pre = bmax[-1] < 38e3
        intr = TB.transit_flags(t, L['box'][..., pre].sum((1, 2)))
        fill = bmax[-1] >= 38e3
        print(v, fill.sum(), flush=True)
        for lm in CEIL:
            nk = np.cumprod(bmax[1:] < lm, axis=0).sum(0)
            for n in (2, 3, 4):
                m = fill & (nk == n)
                if m.sum() == 0:
                    continue
                for name in NAMES:
                    D, E, Dm = TN.depths(t, intr, L[name][:, :n][..., m].sum(-1))
                    res[(v, lm, n, name)] = (D - Dm, E, Dm, m.sum())
    log('TRAPPIST-1 saturating boxes, five visits pooled: D_k - mean (ppm), chi2 about equal depths; WASP-39 the same')
    for lm in CEIL:
        for n in (2, 3, 4):
            for name in NAMES:
                vv = [v for v in TB.VISITS[:5] if (v, lm, n, name) in res]
                if not vv:
                    continue
                dd = np.array([res[(v, lm, n, name)][0] for v in vv])
                ee = np.array([res[(v, lm, n, name)][1] for v in vv])
                mu = (dd/ee**2).sum(0)/(1/ee**2).sum(0)
                se = 1/np.sqrt((1/ee**2).sum(0))
                chi = ((dd/ee)**2).sum()
                w = res.get(('wasp39', lm, n, name))
                log(f'  ceiling {lm/1e3:.0f}, n={n} {name:14s} '
                    + ' '.join(f'{x*1e6:+5.0f}+-{s*1e6:2.0f}' for x, s in zip(mu, se))
                    + f'  chi2 {chi:6.1f}/{(n - 1)*len(vv)}'
                    + (f'   WASP-39 ' + ' '.join(f'{x*1e6:+5.0f}+-{s*1e6:3.0f}' for x, s in zip(w[0], w[1]))
                       + f' chi2 {((w[0]/w[1])**2).sum():6.1f}/{n - 1}' if w else ''))
            log()
    (OUT/'transit_test_weighted.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
