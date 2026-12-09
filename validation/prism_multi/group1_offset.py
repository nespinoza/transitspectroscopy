"""Group 1: an additive offset (bias/superbias mismatch) or a timing factor?

For columns whose rows 11-19 stay below 30 kDN at group 2 (lamp-linearised counts), out of transit:
    G1 = a*G2 + b       (a: first-group time factor, b: additive offset of the column, DN)
fitted across columns of different brightness. An additive offset dilutes group 1's transit depth by b/(G1),
a timing factor does not. Then the measured depth of group 1 minus that of group 2, per column, against the
prediction -D*b_col/G1, with b_col the per-column offset (G1 - a*G2).
  python prism_multi/group1_offset.py <tag> <t1new tag> <run args>      (from validation/)
Output: runs/prism_multi/pixel/group1_offset_<tag>.txt
"""
import sys
import numpy as np

src = open('prism_multi/pixel_transit_cut.py').read().split('lines, store = [], {}')[0]
exec(compile(src, 'prism_multi/pixel_transit_cut.py', 'exec'))
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


for k, (stem, bname, D0) in VIS.items():
    R, T = [], []
    for f in sorted(glob.glob(stem + '_*.npz')):
        zz = np.load(f)
        R.append(zz['ramps'].astype(np.float32))
        T.append(zz['mid_time'])
    R, T, ca = np.concatenate(R), np.concatenate(T), zz['cols']
    R = reset_correct(R, T, stem, zz['rows'])
    p = shape(T, gains(R[:, :1], 1)[:, 0][:, RSEL].sum(1), ca)
    oot = p == 0
    Xa = R[:, :2, RSEL].astype(float)
    hot = np.isin(ca, [cc for _, cc in P['C'].HOT])
    pk = np.median(Xa[oot], 0).max(1)                     # (2, cols)
    ok = (pk[1] < 3e4) & (pk[0] > 1e3) & ~hot
    u = Xa[..., ok]/SC_L
    Y = (u + sum(c*u**(nn + 2) for nn, c in enumerate(E)))*SC_L
    Gc = gains(Y, 1).sum(2)                               # (blocks, 2, cols)
    G1, G2 = np.median(Gc[oot, 0], 0), np.median(Gc[oot, 1], 0)
    A = np.stack([G2, np.ones_like(G2)], 1)
    (a, b), *_ = np.linalg.lstsq(A, G1, rcond=None)
    r = G1 - A @ [a, b]
    sb = 1.4826*np.median(np.abs(r))*np.sqrt(np.linalg.inv(A.T @ A)[1, 1])
    bcol = G1 - a*G2
    d = [amp(Gc[:, g]/np.median(Gc[oot, g], 0), T, p) for g in range(2)]
    dd, sd = d[0][0] - d[1][0], np.hypot(d[0][1], d[1][1])
    D = np.median(d[1][0])
    pred = -D*bcol/G1
    # slope of measured on predicted, and of measured on 1/G1 (common b)
    w = 1/sd**2
    sl = np.sum(w*pred*dd)/np.sum(w*pred**2)
    esl = 1/np.sqrt(np.sum(w*pred**2))
    Bm = np.stack([np.ones_like(G1), -D/G1], 1)
    cb, *_ = np.linalg.lstsq(Bm*np.sqrt(w)[:, None], dd*np.sqrt(w), rcond=None)
    ecb = np.sqrt(np.diag(np.linalg.inv((Bm*w[:, None]).T @ Bm)))
    log(f'\n{k} ({bname}): {ok.sum()} columns, G1 = {a:.4f} G2 {b:+.0f} +- {sb:.0f} DN (column sum, 9 rows); '
        f'per-pixel offset {b/9:+.1f} DN')
    log(f'  depth(g1) - depth(g2): weighted mean {np.sum(w*dd)/w.sum()*1e6:+.0f} +- {1e6/np.sqrt(w.sum()):.0f} ppm; '
        f'faint (G1 < 1e4) {np.sum((w*dd)[G1 < 1e4])/w[G1 < 1e4].sum()*1e6:+.0f}, bright (G1 > 3e4) '
        f'{np.sum((w*dd)[G1 > 3e4])/max(w[G1 > 3e4].sum(), 1e-30)*1e6:+.0f} ppm')
    log(f'  measured on predicted (-D b_col/G1): slope {sl:.2f} +- {esl:.2f};  fit dd = c + b*(-D/G1): '
        f'c {cb[0]*1e6:+.0f} +- {ecb[0]*1e6:.0f} ppm, b {cb[1]:+.0f} +- {ecb[1]:.0f} DN (column)')
(OUT/f'group1_offset_{TAG}{SUF}.txt').write_text('\n'.join(lines) + '\n')
