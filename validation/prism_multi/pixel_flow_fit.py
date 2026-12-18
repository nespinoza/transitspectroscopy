"""Per-pixel strength of charge sharing instead of a per-pixel response curve: does it transfer across trace positions?

pixel_signature_hf.py: the column-to-column pattern the current model leaves is the same for every star at the usual
trace position (r 0.6-0.9 with TRAPPIST-1) and absent at the same detector pixels for TOI-4010 / WASP-19 b /
WASP-103 (and absent in the trace frame too). It depends on the pixel AND on how the light falls across it, as a
per-pixel (per-boundary) strength of charge sharing would: its effect is the flow across the pixel's boundaries,
which is set by the local light gradient. pixel_response_transfer.py: a per-pixel response curve fits the usual
position (-70 % on held-out TRAPPIST-1) but makes the off-centre visits worse.
Model: current best + per pixel p a fractional change of the sharing it feels,
   delta_row,p x (its modelled row-direction flow: row wells, coupling 1 and 2 rows, onset rows, row drift)
 + delta_col,p x (its column-direction flow: coupling columns, onset columns, column drift)
(flow strengths at the baseline theta; not charge conserving: the partner pixel is not adjusted; a test of the idea),
optionally plus the per-pixel response u, u^2. Gaussian prior on delta (fraction) and d; joint solution as in
pixel_response_fit. Train without TOI-4010 / WASP-19 b (and WASP-103, held); they are scored out of sample.
  PRISM_ARCHIVE=1 python prism_multi/pixel_flow_fit.py     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/pixel_flow_fit.txt
"""
import re
from pathlib import Path

import numpy as np

import direction_test as DT
import fill_onset as FO
import flow_law as FL
import joint_depletion as JD
import joint_reach as JR
import joint_shared_law as SL
import pixel_response_fit as PR
import residual_maps as RM
import robust_fit as RF

NPIX = PR.NPIX
ROWF = SL.C_WR[:3] + SL.C_IR + JR.C_I2 + FO.C_OR + DT.D_ROW
COLF = SL.C_IC + FO.C_OC + DT.D_COL


def accumulate(train, drop, Wsh):
    S = Wsh.shape[1]
    G, n = 0, 0
    a = np.zeros((NPIX, S, S))
    r = np.zeros((NPIX, S))
    b = np.zeros((NPIX, S, DT.NP))
    for v in train:
        y, A, pid, _ = PR.load(v)
        k = ~np.isin(pid, drop.get(v, np.zeros(0, int)))
        y, A, pid = y[k], A[k], pid[k]
        B = np.column_stack([y, A])
        G = G + B.T @ B
        n += len(y)
        g = A @ Wsh
        for s in range(S):
            r[:, s] += np.bincount(pid, g[:, s]*y, NPIX)
            for t in range(S):
                a[:, s, t] += np.bincount(pid, g[:, s]*g[:, t], NPIX)
            for j in range(DT.NP):
                b[:, s, j] += np.bincount(pid, g[:, s]*A[:, j], NPIX)
    return dict(G=G, n=n, a=a, r=r, b=b)


def solve(acc, T, idx, sig, s2):
    G = acc['G']
    M = T.T @ G[1:, 1:] @ T
    v = T.T @ G[1:, 0]
    a, r, b = acc['a'][:, idx][:, :, idx], acc['r'][:, idx], acc['b'][:, idx]
    W = np.linalg.inv(a + np.diag(s2/np.asarray(sig)**2)[None])
    bT = b @ T
    M = M - np.einsum('psk,pst,ptl->kl', bT, W, bT)
    v = v - np.einsum('psk,pst,pt->k', bT, W, r)
    q = np.linalg.solve(M, v)
    return T @ q, np.einsum('pst,pt->ps', W, r - bT @ q)


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375',)
    FL.validity = FO.validity_filled
    FL.LFILL = 50e3
    vf = FL.visit_files()
    new = lambda v: bool(re.search(r'_\d{5}o\d{3}e', v))                         # noqa: E731
    held = [v for v in vf if v.startswith(JD.HELD)]
    W103 = [v for v in vf if v.startswith('wasp103')]
    TOI = [v for v in vf if v.startswith('toi4010')]
    train = [v for v in vf if v not in held and v not in W103 and v not in TOI + ['wasp19b']]
    SCS = {'H1 T1': [v for v in held if not new(v) and v.startswith('trappist1')], 'WASP-39': ['wasp39'],
           'H2': [v for v in held if new(v)], 'WASP-103': W103, 'TOI-4010': TOI, 'WASP-19 b': ['wasp19b']}
    allv = sorted(set(sum(SCS.values(), [])))
    M2 = SL.C_CUR[:4] + FO.FLOW + FO.C_OR + FO.C_OC + DT.D_ROW + DT.D_COL
    T = SL.T_of(DT.NP, M2)
    th0 = RM.theta()
    thr0, drop = PR.thresholds(th0, train)
    keep = {}
    for v in allv:
        u, _, rs, Fu = RF.pixel_scores(*PR.load(v)[:3], PR.load(v)[3], th0)
        keep[v] = u[~thr0.bad(rs, Fu)]
    acc0 = PR.accumulate(train, drop)
    th_b, _ = PR.solve(acc0, T, 0, 1, 1)
    s2 = SL.chiG(acc0['G'], acc0['n'], th_b)
    Wsh = np.zeros((DT.NP, 4))
    Wsh[ROWF, 0] = th_b[ROWF]
    Wsh[COLF, 1] = th_b[COLF]
    Wsh[0, 2] = 1
    Wsh[1, 3] = 1
    print('accumulating', flush=True)
    acc = accumulate(train, drop, Wsh)
    lines = [f'train {len(train)} visits (no TOI-4010 / WASP-19 b / WASP-103 / held); chi2/n all pixels / pixels kept '
             f'by the current best clip; shapes: row flow, column flow (fractional delta), response u, u^2']

    def row(name, th, d, idx):
        cells = []
        for k, vs in SCS.items():
            c2 = n = c2k = nk = 0
            for v in vs:
                y, A, pid, _ = PR.load(v)
                res = y - A @ th
                if d is not None:
                    res = res - ((A @ Wsh[:, idx])*d[pid]).sum(1)
                c2 += (res**2).sum()
                n += len(res)
                m = np.isin(pid, keep[v])
                c2k += (res[m]**2).sum()
                nk += m.sum()
            cells.append(f'{k} {c2/n:.5f}/{c2k/nk:.5f}')
        lines.append(f'{name:44s} ' + ' | '.join(cells))
        print(lines[-1], flush=True)

    row('baseline', th_b, None, None)
    for sg in (0.1, 0.3, 1.0):
        th, d = solve(acc, T, [0], [sg], s2)
        row(f'row flow, sigma {sg:g}', th, d, [0])
        th, d = solve(acc, T, [0, 1], [sg, sg], s2)
        row(f'row + column flow, sigma {sg:g}', th, d, [0, 1])
        lines.append(f'    rms delta row/col over pixels with training data: '
                     f'{np.sqrt(np.mean(d[acc0["a"][:, 0, 0] > 0][:, 0]**2)):.3f} / '
                     f'{np.sqrt(np.mean(d[acc0["a"][:, 0, 0] > 0][:, 1]**2)):.3f}')
    for sg in (0.3, 1.0):
        th, d = solve(acc, T, [0, 1, 2, 3], [sg, sg, 0.03, 0.03], s2)
        row(f'row + col flow ({sg:g}) + response u,u2 (0.03)', th, d, [0, 1, 2, 3])
    th, d = solve(acc, T, [2, 3], [0.03, 0.03], s2)
    row('response u,u2 only (0.03)', th, d, [2, 3])
    Path('runs/prism_multi/diff/pixel_flow_fit.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
