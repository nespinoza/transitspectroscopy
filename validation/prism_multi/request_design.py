"""Exposure design for the calibration request: what do more groups buy, and what does saturating past fill cost?

1. Spill: in visits whose peak pixels fill before the last group (WASP-39, TOI-4010 at ~2x fill; TRAPPIST-1 6-group
   visits at 1.8x), the group differences of the rows next to the peak before and after the peak fills, in units of
   the peak's own light per group. A rise after the fill = charge the full peak hands on (spill).
2. Design: from the TRAPPIST-1 1331 o001 and WASP-39 light per pixel, for N groups: how deep the brightest column goes
   (light x N / fill), how many columns go past 1.8x and 2.2x, how many columns bring the peak pixel to 45 kDN
   (recorded), and the peak-row group differences that end between 40 kDN and fill with no full pixel within reach
   (the data the shared + per-pixel fit can use, filled validity). Recorded level from light through the retrained
   50 kDN response curve. Neighbour rows are usable only while the peak is not full, so they stop at share x fill
   whatever N is.
  PRISM_ARCHIVE=1 python prism_multi/request_design.py     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/request_design.txt
"""
from pathlib import Path

import numpy as np

import fill_onset as FO
import flow_law as FL
import transit_test_bestmodel as TB

FILL = 53.5e3
OUT = Path('runs/prism_multi/diff')
TH = np.load(OUT/'retrain_defaults.npz')['50000|M2 clip|train'][:6]
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def light_of(L):
    """light (linear DN) needed to record level L"""
    return L*(1 + TB.curve(TH, L))


def record(Q):
    """recorded level for light Q (inverse of light_of on a grid)"""
    g = np.linspace(0, 70e3, 7001)
    return np.interp(Q, light_of(g), g)


def spill(v, vf):
    X, _ = FL.levels(v, vf)
    dX = np.diff(X, axis=0)
    full = np.cumsum((dX < 0.5*np.maximum(dX[:1], 1)) & (X[:-1] > 25e3), axis=0) > 0
    F = X[1] - X[0]
    pk = F.argmax(0)
    out = []
    for c in np.where(F.max(0) > 8e3)[0]:
        p = pk[c]
        if p < 2 or p > len(F) - 3 or c in FL.HOT:
            continue
        kf = np.argmax(full[:, p, c]) if full[:, p, c].any() else -1     # first group difference with p full
        if kf < 1 or kf > dX.shape[0] - 2:
            continue
        if full[:kf, p - 1:p + 2, c].any():
            continue
        row = []
        for dr in (-2, -1, 1, 2):
            n = p + dr
            nf = full[:, n, c]
            after = [k for k in range(kf + 1, dX.shape[0]) if not nf[k]]
            if not after:
                row.append(np.nan)
                continue
            row.append((dX[after, n, c].mean() - dX[:kf, n, c].mean())/F[p, c])
        tot_b = dX[:kf, :, c].sum(1).mean()
        tot_a = dX[kf + 1:, :, c].sum(1).mean()
        out.append([c, F[p, c], kf, *row, tot_a/tot_b])
    return np.array(out)


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375',)
    vf = FL.visit_files()
    log('== 1. what a full peak hands its neighbours (extra group difference after the peak fills / peak light per '
        'group); column sum after / before the fill')
    for v in ('wasp39', 'toi4010', 'toi4010b', 'toi4010c', 'trappist1_01201o112e04101', 'trappist1_02589o007e04101'):
        s = spill(v, vf)
        if len(s) == 0:
            log(f'  {v:28s} no column whose peak fills before the last group difference')
            continue
        med = np.nanmedian(s[:, 3:], axis=0)
        log(f'  {v:28s} {len(s):3d} columns (peak fills at group difference {np.median(s[:, 2]) + 1:.0f}):  '
            f'row -2 {med[0]:+.3f}  row -1 {med[1]:+.3f}  row +1 {med[2]:+.3f}  row +2 {med[3]:+.3f}  '
            f'column sum after/before {med[4]:.3f}')
    log('\n== 2. design: N groups at the usual position (light per group from the median ramps)')
    for v in ('trappist1_1331o001', 'wasp39'):
        X, _ = FL.levels(v, vf)
        F = X[1] - X[0]
        F[:, FL.HOT] = 0
        pk = F.max(0)
        cols = np.where(pk > 1e3)[0]
        log(f'\n-- {v}: brightest column {pk.max():.0f} DN per group; {len(cols)} columns above 1 kDN per group')
        log(f'  {"N":>3s} {"int (s)":>7s} {"depth":>6s} {">1.8x":>6s} {">2.2x":>6s} {"peak 45k":>8s} '
            f'{"usable 40k-fill":>15s} {"step there (kDN)":>16s}  {"bright nb 40k*":>14s}')
        for N in (5, 6, 7, 8, 10, 12, 15, 20):
            Q = pk[cols, None]*np.arange(1, N + 1)[None]                      # light at groups 1..N
            R = record(Q)
            dep = pk[cols]*N/light_of(FILL)
            reach = (R[:, -1] >= 45e3).sum()
            band = (R[:, 1:] >= 40e3) & (R[:, :-1] < FILL) & (Q[:, 1:] <= light_of(FILL))
            steps = np.diff(R, axis=1)[band]
            # brighter neighbour (share 0.40) passing 40 kDN with the peak still below fill: impossible below 2.5x
            nb = ((0.40*Q >= light_of(40e3)) & (Q <= light_of(FILL))).any(1).sum()
            log(f'  {N:3d} {(N + 1)*0.226:7.2f} {dep.max():6.2f} {(dep > 1.8).sum():6d} {(dep > 2.2).sum():6d} '
                f'{reach:8d} {band.sum():15d} {np.median(steps)/1e3 if steps.size else 0:16.1f}  {nb:14d}')
    log('\n* rows next to the peak reach 40 kDN only after the peak is full; filled validity drops every group '
        'difference within reach of a full pixel, so none of those is usable.')
    (OUT/'request_design.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
