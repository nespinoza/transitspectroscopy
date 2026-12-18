"""Is the structure in the residual maps real, or is the noise underestimated? Split test on one visit.

The median ramp is rebuilt from two disjoint halves of the integration blocks, (a) interleaved (even / odd blocks:
the same times, so stellar and detector drifts are common) and (b) first / second half in time. Each half gets the
residual map of residual_maps.py (same theta, same valid pixels and groups as the full data, light profiled per
pixel). Then:
  measured noise   (r_A - r_B)/2 has the noise of the full-data map; its robust spread is compared with the
                   predicted 1.2533 sqrt((F/gain + 2 RN^2)/N_int) (the value used for the sigma maps)
  repeatability    correlation of r_A and r_B pixel by pixel: real structure repeats, noise does not
Reported per group difference, for the bright core (light > 3000 DN/group) and for the rest (300-3000).
  PRISM_ARCHIVE=1 python prism_multi/residual_split.py [visit]    (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/residual_split_<visit>.txt, prism_multi/doc/archive/residual_split_<visit>.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                       # noqa: E402
import numpy as np                                                    # noqa: E402

import direction_test as DT                                           # noqa: E402
import fill_onset as FO                                               # noqa: E402
import flow_law as FL                                                 # noqa: E402
import joint_depletion as JD                                          # noqa: E402
import residual_maps as RM                                            # noqa: E402

_orig = FL.median_ramp
SPLIT = None          # None (all), ('par', 0|1), ('time', 0|1)


def median_ramp_split(files):
    meds, nbs = [], []
    allR = []
    for i, f in enumerate(files):
        z = np.load(f)
        h = json.loads(str(z['header']))
        R = (z['blk'] - z['bgblk'][:, :, None])[:, :, FL.RW]
        if i == 0:
            tint = float(h['TGROUP'])*(int(h['NGROUPS']) + 1)
            R = R[int(np.ceil(FL.SKIP_S/(tint*int(z['block'])))):]
        allR.append(R)
    if SPLIT is None:
        sel = allR
    elif SPLIT[0] == 'par':
        sel = [R[SPLIT[1]::2] for R in allR]
    else:
        n = sum(len(R) for R in allR)
        cum = np.cumsum([0] + [len(R) for R in allR])
        sel = []
        for R, c in zip(allR, cum):
            idx = np.arange(len(R)) + c
            sel.append(R[(idx < n//2) if SPLIT[1] == 0 else (idx >= n//2)])
    for R in sel:
        if len(R):
            meds.append(np.median(R, axis=0))
            nbs.append(len(R))
    return np.average(meds, axis=0, weights=nbs), sum(nbs)*int(z['block'])


def residual(v, vf, th, ok_full=None, sel_full=None):
    P = JD.prepare(v, vf)
    nint = FL.levels(v, vf)[1]
    if ok_full is not None:
        P['ok'], P['sel'] = ok_full, sel_full
    dX, cols = FO.raw_columns(P)
    cols = cols + DT.drift_columns(P['X'], P['F'])
    corr = sum(t*c for t, c in zip(th, cols) if t != 0)
    F = RM.profile(dX - corr, P['ok'], P['F'])
    r = np.where(P['ok'], F[None] + corr - dX, np.nan)
    return r, F, nint, P


def main():
    global SPLIT
    v = sys.argv[1] if len(sys.argv) > 1 else 'trappist1_1331o001'
    th = RM.theta()
    vf = FL.visit_files()
    FL.median_ramp = median_ramp_split
    SPLIT = None
    r0, F0, n0, P0 = residual(v, vf, th)
    ok, sel = P0['ok'], P0['sel']
    pred = 1.2533*np.sqrt((np.maximum(F0, 0)/JD.GAIN + 2*JD.RN**2)/n0)
    lines = [f'{v}: N_int {n0}; residuals model - data in DN; predicted sigma of the full-data median group difference '
             f'= 1.2533 sqrt((F/{JD.GAIN} + 2 x {JD.RN}^2)/N_int)']
    maps = {}
    for kind in ('par', 'time'):
        rs = []
        for h in (0, 1):
            SPLIT = (kind, h)
            rs.append(residual(v, vf, th, ok, sel)[0])
        rA, rB = rs
        maps[kind] = (rA, rB)
        lines.append(f'\n== split: {"interleaved blocks (even/odd)" if kind == "par" else "first/second half in time"}')
        lines.append(f'  {"group diff":10s} {"light":12s} {"n":>6s} {"meas/pred noise":>16s} {"full RMS/pred":>14s} '
                     f'{"corr(A,B)":>10s} {"RMS (A+B)/2 / RMS (A-B)/2":>26s}')
        for k in range(r0.shape[0]):
            for lab, m in (('> 3000 DN', ok[k] & (F0 > 3000)), ('300-3000', ok[k] & (F0 > 300) & (F0 <= 3000))):
                if m.sum() < 20:
                    continue
                d = 0.5*(rA[k][m] - rB[k][m])
                s = 0.5*(rA[k][m] + rB[k][m])
                meas = 1.4826*np.median(np.abs(d - np.median(d)))
                p = np.median(pred[m])
                corr = np.corrcoef(rA[k][m], rB[k][m])[0, 1]
                lines.append(f'  {k + 1}-{k + 2:<8d} {lab:12s} {m.sum():6d} {meas/p:16.2f} '
                             f'{np.sqrt(np.mean((r0[k][m]/pred[m])**2)):14.1f} {corr:10.3f} '
                             f'{np.sqrt(np.mean(s**2))/np.sqrt(np.mean(d**2)):26.1f}')
    txt = '\n'.join(lines)
    print(txt)
    Path(f'runs/prism_multi/diff/residual_split_{v}.txt').write_text(txt + '\n')
    # figure: group difference 1-2, bright region: half A, half B, (A-B)/2, all in units of the predicted sigma
    rA, rB = maps['par']
    cols = np.nonzero(sel.any(0))[0]
    c0, c1 = cols.min(), min(cols.min() + 180, cols.max())
    rows = np.nonzero(sel.any(1))[0]
    r_0, r_1 = rows.min(), rows.max()
    ng = r0.shape[0]
    fig, axs = plt.subplots(ng, 3, figsize=(16, 1.5*ng + 1), sharex=True, sharey=True, squeeze=False)
    cm = plt.get_cmap('RdBu_r').copy()
    cm.set_bad('0.85')
    for k in range(ng):
        for j, (lab, R) in enumerate((('even blocks', rA), ('odd blocks', rB), ('(even − odd)/2 = noise', 0.5*(rA - rB)))):
            # each half has sqrt(2) x the full-data noise; show halves in their own noise units, the difference in full
            sc = pred*np.sqrt(2) if j < 2 else pred
            ax = axs[k, j]
            im = ax.imshow((R[k]/sc)[r_0:r_1 + 1, c0:c1 + 1], origin='lower', aspect='auto', cmap=cm, vmin=-20,
                           vmax=20, interpolation='nearest',
                           extent=(c0 - .5, c1 + .5, r_0 + FL.RW[0] - .5, r_1 + FL.RW[0] + .5))
            ax.set_title(f'{lab}, group difference {k + 1}-{k + 2}', fontsize=8, loc='left')
    cb = fig.colorbar(im, ax=axs, fraction=0.015, pad=0.01)
    cb.set_label('model − data, in predicted noise σ of that map')
    fig.suptitle(f'{v}: residuals of our model from two disjoint halves of the integrations', fontsize=11)
    fig.savefig(f'prism_multi/doc/archive/residual_split_{v}.png', dpi=110, bbox_inches='tight')


if __name__ == '__main__':
    FL.ARCH_EXCLUDE = ('vhs1256b_03375',)
    FL.validity = FO.validity_filled
    FL.LFILL = 50e3
    main()
