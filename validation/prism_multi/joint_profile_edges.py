"""Row-edge light from the fitted trace profile (trace_profile.py) instead of the pixel-mean (parabolic) reconstruction,
then the per-pixel response scales refitted. If the per-pixel scales of joint_shared_law.py were sharing that follows
the trace's sub-pixel position, they shrink and lose their link to the light shape here.
Column-edge light and the coupling terms are unchanged. Columns with no profile fit fall back to the parabolic edge.
Same data, validity, noise model, held-out split and column layout as joint_shared_law.py.
  python prism_multi/joint_profile_edges.py   (from validation/)
Output: runs/prism_multi/diff/joint_profile_edges.txt, .npz
"""
from pathlib import Path

import numpy as np

import depletion_model as DM
import flow_law as FL
import joint_depletion as JD
import joint_shared_law as SL
import trace_profile as TP

OUT = Path('runs/prism_multi/diff')
SC = 6e4
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def row_terms(X, Ip, M):
    um_all = 0.5*(X[1:] + X[:-1])/SC
    Im = FL.shift(Ip, -1, 0)
    out = {}
    for m in range(1, M + 1):
        um = um_all**m
        out[m] = Ip[None]*(FL.shift(um, 1, 0) - um) + Im[None]*(FL.shift(um, -1, 0) - um)
    return out


def design(P, mode):
    dX, cols = columns(P, mode)
    D = SL.whiten_ids(P, dX, cols)
    B = np.column_stack([D['y'], D['A']])
    D['G'] = B.T @ B
    D['n'] = len(D['y'])
    return D


def columns(P, mode):
    """Unwhitened group differences and design columns (layout of joint_shared_law.py)."""
    X, F = P['X'], P['F']
    dX = np.diff(X, axis=0)
    u = X/SC
    K, MI = SL.K, SL.MI
    cur = [-np.diff(X*u**n, axis=0) for n in range(1, K + 1)]
    W = DM.depletion_terms(X, F, K, 'edge')
    if mode == 'profile':
        ok_all, _ = FL.validity(X, JD.REACH)
        edge, model, par = TP.profile_edges(F, ok_all)
        ppm = DM.edge_light(F, -2)
        Ip = np.where(np.isfinite(edge), edge, ppm)
        R = row_terms(X, Ip, K)
        for m in range(1, K + 1):
            W[('rows', m)] = R[m]
        P['profile'] = (edge, model, par, ppm)
    I = DM.ipc_terms(X, F, MI)
    t = ((np.arange(X.shape[-1]) - 256)/256.)[None, None]
    cols = (cur + [W[('rows', m)] for m in range(1, K + 1)] + [W[('cols', m)] for m in range(1, K + 1)]
            + [I[('rows', m)] for m in range(1, MI + 1)] + [I[('cols', m)] for m in range(1, MI + 1)]
            + [W[('rows', m)]*t for m in (1, 2, 3)] + [W[('rows', m)]*t**2 for m in (1, 2, 3)])
    return dX, cols


def main():
    vf = FL.visit_files()
    vis = sorted(vf)
    SL.lines = lines                                                  # SL.log/evaluate write here
    pc3, wr3, ipc = SL.C_CUR[:3], SL.C_WR[:3], SL.C_IR + SL.C_IC
    bases = {'R0 poly curve + row wells m1-3': pc3 + wr3, 'R2 poly curve + row wells + coupling': pc3 + wr3 + ipc}
    saved = {}
    for mode in ('parabolic', 'profile'):
        data, light = {}, {}
        for v in vis:
            P = JD.prepare(v, vf)
            data[v] = design(P, mode)
            light[v] = P['F']
            if mode == 'profile':
                edge, model, par, ppm = P['profile']
                sel = P['sel']
                m = sel & np.isfinite(model) & (P['ok'].sum(0) > 0)
                rr = np.abs(model - P['F'])[m].sum()/np.abs(P['F'][m]).sum()
                core = sel & np.isfinite(edge) & (P['F'] > 2000)
                print(f'{v}: profile misfit {rr*100:.1f}% of light; median s1 {np.nanmedian(par[:, 1]):.2f}, '
                      f's2 {np.nanmedian(par[:, 2]):.2f}, A2/(A1+A2) {np.nanmedian(par[:, 4]/(par[:, 3] + par[:, 4])):.2f}; '
                      f'edge/parabolic at bright edges {np.median(edge[core]/np.maximum(ppm[core], 1)):.3f}',
                      flush=True)
            else:
                print(v, data[v]['n'], flush=True)
        istr = [v for v in vis if not v.startswith(JD.HELD)]
        iste = [v for v in vis if v.startswith(JD.HELD)]
        Gall, nall = SL.gsum([data[v] for v in vis])
        Gtr, _ = SL.gsum([data[v] for v in istr])
        Gte, nte = SL.gsum([data[v] for v in iste])
        log(f'\n=== row-edge light: {mode}')
        log(f'{"model":44s} {"npar":>4s} {"chi2/n":>8s} {"held-out":>9s}   curve % 5/10/20/30 kDN')
        for name, cols in bases.items():
            th = SL.evaluate(name, Gall, nall, Gtr, Gte, nte, SL.T_of(SL.NP, cols), np.zeros(SL.NP))
            log('      H_rows 5/10/20/30/38k ' + ' '.join(f'{SL.hpoly(th[wr3], x):+.4f}' for x in SL.UU))
        for name, cols in bases.items():
            out = SL.per_pixel(data, vis, istr, iste, SL.T_of(SL.NP, cols), cols, 0.2, name)
            d = out['d'].reshape(24, 512)
            saved[f'{mode}|{name}'] = d
            summarize(d, light, vis)
        del data
    np.savez(OUT/'joint_profile_edges.npz', **{f'd_{i}': d for i, d in enumerate(saved.values())},
             names=np.array(list(saved)))
    (OUT/'joint_profile_edges.txt').write_text('\n'.join(lines) + '\n')


def summarize(d, light, vis):
    seen = d != 0
    big = np.abs(d) > 0.1
    log(f'      d_p: robust rms {1.4826*np.median(np.abs(d[seen])):.3f}, |d|>0.1 in {big.sum()} px; row medians '
        + ' '.join(f'{r + 4}:{np.median(d[r][big[r]]):+.2f}' for r in range(24) if big[r].sum() > 10))
    cs = []
    for v in vis:
        F = light[v]
        frac = F/np.maximum(F[6:22].sum(0), 1)
        m = big & (F > 500)
        if m.sum() > 30:
            cs.append(np.corrcoef(d[m], frac[m])[0, 1])
    log(f'      corr(d_p, light fraction of the pixel) over exposures: median {np.median(cs):+.2f}, '
        f'range {np.min(cs):+.2f} .. {np.max(cs):+.2f}')


if __name__ == '__main__':
    main()
