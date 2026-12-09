"""Is the per-group depth excess near the fill a matter of level, of group (time), or of the reference?

Two tests on real transits, same estimator and transit shape as pixel_transit_cut.py.
(1) Faint columns, outside the bright part (all five groups below 30 kDN): per-group depth from counts gained,
    linearised with the global lamp curve, no physical model. A group-dependent depth here is not fill physics
    (first read, reset, bias, timing). Each group's depth minus the mean of groups 2-5, mean over columns.
(2) Patch columns, physical model: the depth of each group alone minus that of group 2 alone, in cells of
    (level the brightest pixel of the column and its neighbours reaches at the end of the group) x
    (level it reaches by the end of group 5: how soon it fills).
  python prism_multi/group_vs_level.py <tag> <t1new tag> <run args>      (from validation/)
Output: runs/prism_multi/pixel/group_vs_level_<tag>.txt
"""
import sys
import numpy as np

src = open('prism_multi/pixel_transit_cut.py').read().split('lines, store = [], {}')[0]
exec(compile(src, 'prism_multi/pixel_transit_cut.py', 'exec'))
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def wmean(d, s):
    w = 1/s**2
    m = np.sum(w*d)/w.sum()
    chi = np.sum(w*(d - m)**2)/max(len(d) - 1, 1)
    return m, np.sqrt(max(chi, 1)/w.sum())


CUR = ((0, 30e3), (30e3, 45e3), (45e3, 53e3), (53e3, 1e9))
FIN = ((0, 45e3), (45e3, 55e3), (55e3, 70e3), (70e3, 1e9))
pool1, pool2 = {}, {}
for k, (stem, bname, D0) in VIS.items():
    R, T = [], []
    for f in sorted(glob.glob(stem + '_*.npz')):
        zz = np.load(f)
        R.append(zz['ramps'].astype(np.float32))
        T.append(zz['mid_time'])
    R, T, cols_all = np.concatenate(R), np.concatenate(T), zz['cols']
    ng = R.shape[1]
    p = shape(T, gains(R[:, :1], 1)[:, 0][:, RSEL].sum(1), cols_all)
    oot = p == 0
    # (1) faint columns, model-free
    Xa = R[:, :, RSEL].astype(float)
    pk_all = np.median(Xa[oot], 0).max(1)                     # (groups, cols)
    faint = (pk_all[-1] < 3e4) & (pk_all[0] > 3e3) & ((cols_all < 80) | (cols_all > 140))
    hot = np.zeros(len(cols_all), bool)
    for rr_, cc in P['C'].HOT:
        hot |= cols_all == cc
    faint &= ~hot
    u = Xa[..., faint]/SC_L
    Y = (u + sum(c*u**(nn + 2) for nn, c in enumerate(E)))*SC_L
    Gf = gains(Y, 1).sum(2)                                    # (blocks, groups, cols)
    dg = []
    for g in range(ng):
        y = Gf[:, g]/np.median(Gf[oot, g], 0)
        d, s, _ = amp(y, T, p)
        dg.append((d, s))
    D = np.array([d for d, _ in dg]); S = np.array([s for _, s in dg])
    base = D[1:].mean(0)
    log(f'\n{k}: (1) {faint.sum()} faint columns (end of group 5 < 30 kDN), model-free; group depth minus mean of '
        f'groups 2-5 (ppm); mean depth {np.median(base)*1e6:.0f} ppm')
    out = []
    for g in range(ng):
        m, e = wmean(D[g] - base, S[g])
        out.append(f'g{g+1} {m*1e6:+5.0f}+-{e*1e6:3.0f}')
        pool1.setdefault(k[:9] if k.startswith('trappist1') and k != 'trappist1new' else k, []).append(None)
    log('    ' + '   '.join(out))
    # (2) patch, physical model
    jw = np.isin(cols_all, np.arange(cols[0] - 1, cols[-1] + 2))
    Xw = R[..., jw].astype(float)
    X = Xw[..., 1:-1]
    G = gains(X, 1)[:, :, RSEL].sum(2)
    pw = np.median(Xw[oot], 0).max(1)
    peak3 = np.maximum(np.maximum(pw[:, :-2], pw[:, 1:-1]), pw[:, 2:])
    # level the brightest pixel would reach by group 5 (extrapolated from groups 1-2 when it has filled)
    lin5 = pw[0] + (ng - 1)*(pw[1] - pw[0])
    fin = np.maximum(np.maximum(lin5[:-2], lin5[1:-1]), lin5[2:])
    Rg = model_R(k, ng, D0)
    one = []
    for g in range(ng):
        yg = G[:, g]/Rg[g]
        d, s, _ = amp(yg, T, p)
        one.append((d, s))
    D2 = np.array([d for d, _ in one]); S2 = np.array([s for _, s in one])
    log(f'  (2) patch, physical model: depth of each group alone minus group 2 alone (ppm); rows = level now, '
        'cols = level by group 5 (extrapolated)')
    log('      ' + ''.join(f'{"%d-%d" % (lo/1e3, min(hi, 99e3)/1e3):>22s}' for lo, hi in FIN))
    for lo, hi in CUR:
        row = []
        for flo, fhi in FIN:
            cell = []
            for g in range(2, ng):
                s_ = (peak3[g] >= lo) & (peak3[g] < hi) & (fin >= flo) & (fin < fhi)
                for j in np.where(s_)[0]:
                    cell.append((g, D2[g, j] - D2[1, j], np.hypot(S2[g, j], S2[1, j])))
            pool2.setdefault((k in SELECT, lo, flo), []).extend(cell)
            if len(cell) >= 2:
                m, e = wmean(np.array([c[1] for c in cell]), np.array([c[2] for c in cell]))
                gs = ''.join(sorted({str(c[0] + 1) for c in cell}))
                row.append(f'{m*1e6:+5.0f}+-{e*1e6:3.0f} g{gs:3s}({len(cell):2d})')
            else:
                row.append(' '*22)
        log(f'  {"%d-%d" % (lo/1e3, min(hi, 99e3)/1e3):>6s}' + ''.join(f'{c:>22s}' for c in row))

log('\n=== (2) pooled over the four 1331 visits ===')
log('      ' + ''.join(f'{"%d-%d" % (lo/1e3, min(hi, 99e3)/1e3):>22s}' for lo, hi in FIN))
for lo, hi in CUR:
    row = []
    for flo, fhi in FIN:
        cell = pool2.get((True, lo, flo), [])
        if len(cell) >= 2:
            m, e = wmean(np.array([c[1] for c in cell]), np.array([c[2] for c in cell]))
            gs = ''.join(sorted({str(c[0] + 1) for c in cell}))
            row.append(f'{m*1e6:+5.0f}+-{e*1e6:3.0f} g{gs:3s}({len(cell):2d})')
        else:
            row.append(' '*22)
    log(f'  {"%d-%d" % (lo/1e3, min(hi, 99e3)/1e3):>6s}' + ''.join(f'{c:>22s}' for c in row))
(OUT/f'group_vs_level_{TAG}.txt').write_text('\n'.join(lines) + '\n')
