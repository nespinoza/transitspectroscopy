"""Model-independent screen for bad or misbehaving pixels, per visit, in normalised counts.

Healthy pixels look like their neighbours along the dispersion direction: the same row (same place in the light
profile) and adjacent columns (nearly the same light and level). Each pixel is compared with the running median of
the +-1..3 columns either side in its own row (itself excluded), in two normalised quantities:
  profile  p = F_early / column total (rows 4-27, from the row-median-filtered light, so one hot pixel cannot
           depress the whole column): its share of the column's light
           (dead, hot, low- or high-response pixels).  F_early = mean of group differences 1-2 (from group 1 on).
  shape    n_k = g_k / F_early for the group differences that are valid (no full pixel within reach, level ceiling):
           the normalised ramp, i.e. the linear-vs-observed curve (RC / decaying / telegraph / odd nonlinearity).
           Compared at the same level: each neighbour's curve n_q(X) is interpolated to the pixel's levels X_p,k
           (adjacent columns sit at slightly different levels where the response is steep).
Scale: robust (1.4826 MAD) spread of the deviations over all lit pixels of the same row, separately for the shape
in level bands (0-20, 20-30, 30-38, 38-45, > 45 kDN), so rows and levels set their own norm; a row-band with < 30
values uses the band's scale pooled over rows, and shape deviations < FLOOR = 3 % are never flagged (near fill a row
has few pixels per band and healthy neighbours differ by 1-2 %; the RC pixel (18, 60) is ~10 % off). Flag at K = 10:
  profile |p - med| > K s_row and > PFLOOR med (25 %: a pixel's own sensitivity is profiled out by the fit),     shape  max_k |n_k - med_k| > K s_(row, level band).
Screened = pixels whose neighbours are lit (row median of F_early > 20 DN per group: the light the pixel should
have, so dead pixels are screened) or that are lit themselves (hot pixels in the dark). Hot columns (flow_law.HOT)
are not screened.
Uses the raw median ramp (before flow_law.bad_fix and the DQ fix), so the screen sees what the detector recorded.
  PRISM_ARCHIVE=1 python prism_multi/pixel_screen.py      (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/pixel_screen.{npz,txt}: per visit masks (rows 4-27 x 512) 'prof|v', 'shape|v'
"""
import numpy as np

import fill_onset as FO
import flow_law as FL
import joint_depletion as JD

K = 10.0
PFLOOR = 0.25         # profile: only pixels whose light is > 25 % off their neighbours' are flagged
FLOOR = 0.03          # shape deviations below 3 % of the pixel's light are never flagged
W = 3
LEV = np.array([-np.inf, 20e3, 30e3, 38e3, 45e3, np.inf])
OUT = FL.Path('runs/prism_multi/diff')


def row_median(a, valid):
    """Median over columns c-W..c-1, c+1..c+W of a[..., r, c], using only valid entries (nan otherwise)."""
    b = np.where(valid, a, np.nan)
    st = np.stack([np.roll(b, s, axis=-1) for s in list(range(-W, 0)) + list(range(1, W + 1))])
    with np.errstate(all='ignore'):
        return np.nanmedian(st, axis=0), np.isfinite(st).sum(0)


def mad(x):
    x = x[np.isfinite(x)]
    return 1.4826*np.median(np.abs(x - np.median(x))) if len(x) >= 10 else np.nan


def screen(v, vf):
    R, _ = FL.median_ramp(vf[v])
    X = R - R[:1] + (R[1] - R[0])
    ok, _ = FO.validity_filled(X, JD.REACH)
    g = np.diff(X, axis=0)
    Fe = g[:2].mean(0)
    allpix = np.ones_like(Fe, bool)
    allpix[:, np.clip(np.concatenate([FL.HOT - 1, FL.HOT, FL.HOT + 1]), 0, 511)] = False
    lit = (row_median(Fe, allpix)[0] > 20) | (Fe > 20)
    lit[:, np.clip(np.concatenate([FL.HOT - 1, FL.HOT, FL.HOT + 1]), 0, 511)] = False
    lit[:, :2] = lit[:, -2:] = False
    # profile
    # column total from the neighbour-filtered light: one hot pixel would otherwise depress every share in its column
    Fm = row_median(Fe, allpix)[0]
    p = Fe/np.maximum(np.nansum(np.maximum(Fm, 0), axis=0, keepdims=True), 1)
    mp, nn = row_median(p, lit)
    dp = np.where(lit & (nn >= 3), p - mp, np.nan)
    sp = np.array([mad(dp[r]) for r in range(dp.shape[0])])
    with np.errstate(all='ignore'):
        prof = (np.abs(dp) > K*sp[:, None]) & (np.abs(dp) > PFLOOR*mp)  # sensitivity differences are profiled out by the fit
    # shape
    n = g/np.maximum(Fe, 1)[None]
    val = ok & lit[None] & (Fe > 20)[None]
    Xm = 0.5*(X[1:] + X[:-1])
    dn = np.full_like(n, np.nan)
    for r, c in zip(*np.nonzero(val.any(0))):
        ks = np.nonzero(val[:, r, c])[0]
        refs = []
        for dc in list(range(-W, 0)) + list(range(1, W + 1)):
            q = c + dc
            if q < 0 or q > 511:
                continue
            kq = np.nonzero(val[:, r, q])[0]
            if len(kq) < 2:
                continue
            xq, nq = Xm[kq, r, q], n[kq, r, q]
            o = np.argsort(xq)
            ref = np.interp(Xm[ks, r, c], xq[o], nq[o], left=np.nan, right=np.nan)
            refs.append(ref)
        if len(refs) >= 3:
            with np.errstate(all='ignore'):
                med = np.nanmedian(np.stack(refs), axis=0)
                cnt = np.isfinite(np.stack(refs)).sum(0)
            dn[ks, r, c] = np.where(cnt >= 3, n[ks, r, c] - med, np.nan)
    band = np.clip(np.searchsorted(LEV, Xm) - 1, 0, len(LEV) - 2)
    z = np.zeros_like(dn)
    pooled = [mad(dn[band == b]) for b in range(len(LEV) - 1)]
    for r in range(dn.shape[1]):
        for b in range(len(LEV) - 1):
            m = band[:, r] == b
            s = mad(dn[:, r][m]) if np.isfinite(dn[:, r][m]).sum() >= 30 else pooled[b]
            if np.isfinite(s):
                z[:, r][m] = np.abs(dn[:, r][m])/max(s, FLOOR/K)
    with np.errstate(invalid='ignore'):
        shape = np.nan_to_num(z).max(0) > K
    return prof & lit, shape & lit, lit, X


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375',)
    FL.LFILL = 50e3
    vf = FL.visit_files()
    out, lines = {}, []
    tot = dict(lit=0, prof=0, shape=0, dq_lit=0, dq_caught=0)
    for v in sorted(vf):
        prof, shape, lit, X = screen(v, vf)
        dq = np.load(vf[v][0])['mask_dq'][FL.RW] & 1 > 0
        out[f'prof|{v}'], out[f'shape|{v}'] = prof, shape
        bad = prof | shape
        tot['lit'] += lit.sum()
        tot['prof'] += prof.sum()
        tot['shape'] += shape.sum()
        tot['dq_lit'] += (dq & lit).sum()
        tot['dq_caught'] += (dq & lit & bad).sum()
        bright = lit & (X[-1] > 30e3)
        lines.append(f'{v:34s} lit {lit.sum():5d}  profile {prof.sum():4d}  shape {shape.sum():4d}  '
                     f'DQ lit {(dq & lit).sum():3d} caught {(dq & lit & bad).sum():3d}  '
                     f'flagged above 30 kDN {(bad & bright).sum():3d}/{bright.sum():4d}')
        print(lines[-1], flush=True)
    lines.insert(0, f'K = {K}; lit pixels {tot["lit"]}; profile flags {tot["prof"]} ({tot["prof"]/tot["lit"]*100:.2f} %); '
                    f'shape flags {tot["shape"]} ({tot["shape"]/tot["lit"]*100:.2f} %); CRDS DO_NOT_USE among lit '
                    f'{tot["dq_lit"]}, of which flagged {tot["dq_caught"]}')
    print(lines[0])
    np.savez_compressed(OUT/'pixel_screen.npz', **out)
    (OUT/'pixel_screen.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
