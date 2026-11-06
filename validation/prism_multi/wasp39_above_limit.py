"""Can groups past the 53 kDN limit be used? A transit is the same ramp played slower, so if the column sum
depends only on accumulated light, its fractional change at group k is d t C'(t)/C at that group, whether
or not the ramp is straight. Measured in the data: out of transit against mid-transit, per group, per
column sum, relative to the first group (so the planet's spectrum cancels). Predicted: from the column's own
increments. Then least-squares spectra with higher read limits against SOSS. Run from validation/.
Output: runs/wasp39/juliet/above_limit.txt.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_colsum_lc as C  # noqa: E402

OUT = Path('runs/wasp39/juliet')
ramps, times, first, rows, cols, block = C.load_blocks(C.VISITS['wasp39'], 'runs/prism_multi/means')
k = first >= 1000
ramps, times = ramps[k], times[k]
T0 = json.load(open(OUT/'white_prism.json'))['t0'] - 2400000.5
wl = C.wavelengths(cols)
L = C.own_curve('lamp')
tt = np.arange(1, 6.)
in_t = np.abs(times - T0) < 0.035
oot = np.abs(times - T0) > 0.09
x = times - times.mean()
lines = []


def sums(half):
    rs = np.abs(rows - 15) <= half
    return np.concatenate([L(ramps[c]).reshape(len(c), 5, 16, 320)[:, :, rs].sum(2) for c in np.array_split(np.arange(len(ramps))[:, None].ravel(), 8)])


def frac(S):
    """Fractional dimming per group and column: linear baseline per group from out of transit."""
    out = np.zeros(S.shape[1:])
    for g in range(5):
        A = np.c_[np.ones(oot.sum()), x[oot]]
        co = np.linalg.lstsq(A, S[oot, g], rcond=None)[0]
        base = np.c_[np.ones(in_t.sum()), x[in_t]] @ co
        out[g] = 1 - np.mean(S[in_t, g]/base, axis=0)
    return out


def pred(S):
    """t C'/C per group from the mean ramp; central differences, one-sided at the ends."""
    m = np.median(S[oot], axis=0)
    p = np.zeros(m.shape)
    inc = np.diff(np.r_[np.zeros((1, m.shape[1])), m], axis=0)
    for g in range(5):
        if g == 0:
            s = inc[0]
        elif g == 4:
            s = inc[4] + 0.5*(inc[4] - inc[3])
        else:
            s = 0.5*(inc[g] + inc[g + 1])
        p[g] = tt[g]*s/m[g]
    return p, m


rng = np.random.default_rng(1)
for half in (5, 8):
    S = sums(half)
    F, (P, M) = frac(S), pred(S)
    lines.append(f'\nrows +-{half}: dimming at each group relative to group 1, measured (error) and predicted from the ramp')
    for lo, hi, lab in ((90, 105, 'cols 90-105'), (105, 121, 'cols 105-121'), (121, 133, 'cols 121-133'), (150, 200, 'cols 150-200 control')):
        m = (cols >= lo) & (cols < hi)
        # group 1 alone is noisy, so normalise by the band sum of groups 1 and 2 measured, and of predicted
        meas = F[:, m].mean(1)
        pr = P[:, m].mean(1)
        boot = []
        nb = 200
        idx_i, idx_o = np.nonzero(in_t)[0], np.nonzero(oot)[0]
        sb = S[:, :, m].mean(2)
        for _ in range(nb):
            ii = rng.choice(idx_i, len(idx_i))
            oo = rng.choice(idx_o, len(idx_o))
            v = []
            for g in range(5):
                A = np.c_[np.ones(len(oo)), x[oo]]
                c_ = np.linalg.lstsq(A, sb[oo, g], rcond=None)[0]
                v.append(1 - np.mean(sb[ii, g]/(np.c_[np.ones(len(ii)), x[ii]] @ c_)))
            boot.append(v)
        boot = np.array(boot)
        e = boot.std(0)
        ratio_m = meas/meas[0]
        ratio_p = pr/pr[0]
        lines.append(f'  {lab:22s} charge sum (kDN): ' + ' '.join(f'{v/1e3:6.0f}' for v in np.median(M[:, m], axis=1)))
        lines.append(f'  {"":22s} dimming (ppm):    ' + ' '.join(f'{1e6*v:6.0f}' for v in meas) + '   +- ' + ' '.join(f'{1e6*v:4.0f}' for v in e))
        lines.append(f'  {"":22s} measured/group 1: ' + ' '.join(f'{v:6.3f}' for v in ratio_m))
        lines.append(f'  {"":22s} predicted:        ' + ' '.join(f'{v:6.3f}' for v in ratio_p))
    print('\n'.join(lines[-17:]), flush=True)
del ramps
sp = np.load(OUT/'spectra_lit.npz')['soss']
lines.append('\nleast-squares spectra with the slope factor against SOSS, 0.04 um bins, one level removed; groups used in columns 89-121')
wide = np.load(C.WIDE_LD)
for xmax, half in ((53e3, 5), (56e3, 5), (70e3, 5), (70e3, 8)):
    r = C.run('wasp39', None, directory='runs/prism_multi/means', quiet=True, xmax=xmax, half_rows=half)
    c, d, e = r['centres'].round(2), 1e6*r['depth']/r['kappa'], 1e6*r['error']
    com, ia, ib = np.intersect1d(c, sp[:, 0].round(2), return_indices=True)
    row = []
    for lo, hi in ((0.86, 2.06), (0.94, 1.5), (2.06, 2.8)):
        m = (com > lo) & (com < hi)
        dd = d[ia][m] - sp[ib, 1][m]
        ee = np.hypot(e[ia][m], sp[ib, 2][m])
        w = 1/ee**2
        mu = (dd*w).sum()/w.sum()
        cc = com[m]
        cub = dd - np.polyval(np.polyfit(cc, dd, 3), cc)
        row.append(f'{lo}-{hi}: mean {mu:+5.0f}, scatter {dd.std():4.0f} (cubic {cub.std():4.0f}), PRISM error {np.median(e[ia][m]):3.0f}, chi2 {((dd - mu)**2*w).sum():6.1f}/{m.sum() - 1}')
    sel = (r['cols'] >= 89) & (r['cols'] < 122)
    lines.append(f'  limit {xmax/1e3:.0f} kDN, rows +-{half}: groups {np.median(r["reads"][sel]):.0f}; factor in 0.94-1.5 um {np.nanmedian(r["kappa"][(r["centres"] > 0.94) & (r["centres"] < 1.5)]):.3f}')
    lines.append('     ' + ' | '.join(row))
    print('\n'.join(lines[-2:]), flush=True)
(OUT/'above_limit.txt').write_text('\n'.join(lines) + '\n')
