"""Transit test of the per-pixel response (pixel_response_fit.py): do the group differences agree on the depth?

Per block (20 integrations), the linearised group differences k summed over 3-column boxes (rows 4-27, so charge
moving between rows cancels inside a box and only the response Q_p(X) matters). Each k's light curve is fitted with
a + b t + D_k s(t); a correct response gives equal D_k (transit_test_bestmodel / transit_test_nearfill).
Responses (all trained without the held-out TRAPPIST-1 visits and WASP-39, 50 kDN ceiling, filled validity):
  current        the current best model's common curve (drift model, pixel screen, 10 sigma clip; residual_maps)
  joint s        the common curve of the joint fit with per-pixel terms (u^1..3, prior sigma s), WITHOUT d_p
  joint s + pix  the same curve + each pixel's own deviation sum_s d_(p,s) u^s (pixels without training light: 0)
Box classes: (a) boxes whose peak pixel stays below 38 kDN at read 5, by peak 0-10 / 10-38 kDN, all four group
differences; (b) TRAPPIST-1's filling boxes (peak > 38 kDN at read 5), group differences ending below 45 / 50 kDN,
grouped by how many are kept (n = 2, 3, 4).
  PRISM_ARCHIVE=1 python prism_multi/transit_test_pixel.py     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/transit_test_pixel.{txt,npz}
"""
import glob

import numpy as np

import flow_law as FL
import residual_maps as RM
import transit_test_bestmodel as TB
import transit_test_nearfill as TN

OUT = TB.OUT
Z = np.load(OUT/'pixel_response_fit.npz')
CFG = ['+ per-pixel u^1..3, sigma 0.03', '+ per-pixel u^1..3, sigma 0.1']
TH0 = RM.theta()
RESP = {'current': (TH0[:6], None)}
for c in CFG:
    s = c.split('sigma ')[1]
    th, d = Z[f'theta|{c}'], Z[f'd|{c}']
    RESP[f'joint {s}'] = (th[:6], None)
    RESP[f'joint {s} + pix'] = (th[:6], d.reshape(24, 512, -1))
NAMES = list(RESP)
CEIL = [45e3, 50e3]
CLS = [(0, 10e3), (10e3, 38e3)]
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def Q(name, X):
    c, d = RESP[name]
    u = X/TB.SC
    out = 1 + TB.curve(c, X)
    if d is not None:
        out = out + sum(d[..., s]*u**(s + 1) for s in range(d.shape[-1]))
    return X*out


def box_series(v, vf):
    Xmed, _ = FL.levels(v, vf)
    bad = TB.bad_mask(Xmed)
    lit = np.where((Xmed[1] - Xmed[0]).sum(0) > 300)[0]
    bc = TB.box_cols(max(lit.min(), 16), min(lit.max(), 500))
    colmax = Xmed.max(1)
    nbmax = np.maximum(np.maximum(colmax, np.roll(colmax, 1, -1)), np.roll(colmax, -1, -1))
    bmax = nbmax[:, bc].max(-1)                                         # (ng, B): box + neighbours, per read
    L = {n: [] for n in NAMES}
    tt = []
    files = sorted(f for f in glob.glob(f'runs/prism_multi/full/full_{v}_*-seg*.npz') if not f.endswith('.part.npz'))
    for i, f in enumerate(files):
        z = np.load(f)
        R = (z['blk'] - z['bgblk'][:, :, None])[:, :, FL.RW]
        sl = slice(TB.SKIP, None) if i == 0 else slice(None)
        R = R[sl]
        X = TB.fix(R - R[:, :1] + (R[:, 1:2] - R[:, :1]), bad[None, None])
        del R
        for n in NAMES:
            L[n].append(np.diff(Q(n, X).sum(2)[..., bc].sum(-1), axis=1))   # (nb, ng-1, B)
        tt.append(z['mid_time'][sl])
        del X
    t = (np.concatenate(tt) - np.concatenate(tt)[0])*24
    return t, {n: np.concatenate(L[n]) for n in NAMES}, bmax


def pool(res, keys, vv):
    dd = np.array([res[k][0] for k in keys])
    ee = np.array([res[k][1] for k in keys])
    mu = (dd/ee**2).sum(0)/(1/ee**2).sum(0)
    se = 1/np.sqrt((1/ee**2).sum(0))
    return mu, se, ((dd/ee)**2).sum(), dd.shape[1]*len(keys) - len(keys)


def main():
    vf = FL.visit_files()
    res = {}
    for v in TB.VISITS:
        t, L, bmax = box_series(v, vf)
        pre = bmax[-1] < 38e3
        intr = TB.transit_flags(t, L['current'][..., pre].sum((1, 2)))
        log(f'\n{v}: {len(t)} blocks, in transit {intr.sum()}; boxes below 38 kDN {pre.sum()}, filling {(~pre).sum()}')
        for j, (a, b) in enumerate(CLS):
            m = pre & (bmax[-1] >= a) & (bmax[-1] < b)
            for name in NAMES:
                D, E, Dm = TN.depths(t, intr, L[name][..., m].sum(-1))
                res[(v, f'peak {a/1e3:.0f}-{b/1e3:.0f} kDN', name)] = (D - Dm, E, Dm, m.sum())
        for lm in CEIL:
            nk = np.cumprod(bmax[1:] < lm, axis=0).sum(0)
            for n in (2, 3, 4):
                m = ~pre & (nk == n)
                if m.sum() == 0:
                    continue
                for name in NAMES:
                    D, E, Dm = TN.depths(t, intr, L[name][:, :n][..., m].sum(-1))
                    res[(v, f'fill, ceiling {lm/1e3:.0f}, keep {n}', name)] = (D - Dm, E, Dm, m.sum())
    log('\n=== D_k - mean depth (ppm), TRAPPIST-1 five held-out visits pooled; chi2 about equal depths; WASP-39 ===')
    classes = sorted({k[1] for k in res}, key=lambda s: (s.startswith('fill'), s))
    out = {}
    for cl in classes:
        log(f'\n-- {cl}')
        for name in NAMES:
            keys = [(v, cl, name) for v in TB.VISITS[:5] if (v, cl, name) in res]
            if not keys:
                continue
            mu, se, chi, dof = pool(res, keys, None)
            nb = sum(res[k][3] for k in keys)
            depth = np.mean([res[k][2] for k in keys])
            w = res.get(('wasp39', cl, name))
            wtxt = ''
            if w:
                wtxt = (f'   WASP-39 ({w[3]}) ' + ' '.join(f'{x*1e6:+5.0f}+-{s*1e6:3.0f}' for x, s in zip(w[0], w[1]))
                        + f' chi2 {((w[0]/w[1])**2).sum():6.1f}/{len(w[0]) - 1}')
            log(f'  {name:18s} ({nb:3d} box-visits, depth {depth*1e6:5.0f}) '
                + ' '.join(f'{x*1e6:+5.0f}+-{s*1e6:2.0f}' for x, s in zip(mu, se)) + f'  chi2 {chi:6.1f}/{dof}' + wtxt)
            out[f'{cl}|{name}'] = np.r_[mu, se, chi, dof]
    (OUT/'transit_test_pixel.txt').write_text('\n'.join(lines) + '\n')
    np.savez(OUT/'transit_test_pixel.npz', **out)


if __name__ == '__main__':
    main()
