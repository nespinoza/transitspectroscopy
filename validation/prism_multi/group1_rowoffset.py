"""Can group 1 be kept if the reset level of each row is modelled in time?

The reset level (bias) is set once per integration and is the same in every read of the ramp, so it cancels in
the gains of groups 2.. and stays only in group 1. The darks show it moving by whole rows (dark_group1.py).
Test: measure, block by block, the offset of each row from columns with no light, subtract it from every group
of every column, and see whether group 1's transit depth then agrees with group 2's.

Row offset of a block: in faint columns (group-2 level < 2 kDN in rows 8-23), r = G1 - rho G2 per pixel (rho the
pixel's out-of-transit G1/G2, which takes out the light and the static offset), median over the columns, minus
its out-of-transit median. Faint columns are split in two halves (alternate columns): the covariance of the two
halves' offsets is the part common to the row (signal), their difference is noise. The depth test then uses
the columns at 1-30 kDN (none of them faint), as in group1_offset.py: depth(group 1) - depth(group 2) per column.
  python prism_multi/group1_rowoffset.py <run args as pixel_transit_cut.py>     (from validation/; PTC_SHAPE=run)
Output: runs/prism_multi/pixel/group1_rowoffset_<tag>.txt
"""
import os
import sys

import numpy as np

os.environ.setdefault('PTC_SHAPE', 'run')
src = open('prism_multi/pixel_transit_cut.py').read().split('lines, store = [], {}')[0]
exec(compile(src, 'prism_multi/pixel_transit_cut.py', 'exec'))
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def runmean(M, h):
    """Running mean over +-h blocks (edges shortened)."""
    c = np.cumsum(np.vstack([np.zeros((1, M.shape[1])), M]), 0)
    i = np.arange(len(M))
    lo, hi = np.maximum(i - h, 0), np.minimum(i + h + 1, len(M))
    return (c[hi] - c[lo])/(hi - lo)[:, None]


log('Row offset in time from faint columns, subtracted from all groups; depth(group 1) - depth(group 2) per '
    'column at 1-30 kDN. Offsets in DN per pixel unless stated; trace sum = rows 11-19, DN per column.')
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
    hot = np.isin(ca, [cc for _, cc in P['C'].HOT])
    G1, G2 = R[:, 0].astype(float), (R[:, 1] - R[:, 0]).astype(float)
    lev = np.median(R[oot, 1], 0)
    faint = (lev.max(0) < 2e3) & ~hot
    m1, m2 = np.median(G1[oot], 0), np.median(G2[oot], 0)
    rho = np.where(np.abs(m2) > 1, m1/np.where(np.abs(m2) > 1, m2, 1), 0.)
    rr = G1 - rho*G2
    fi = np.where(faint)[0]

    def Mof(idx):
        m = np.median(rr[:, :, idx], 2)
        return m - np.median(m[oot], 0)

    MA, MB, MF = Mof(fi[0::2]), Mof(fi[1::2]), Mof(fi)
    sig = np.array([np.cov(MA[:, j], MB[:, j])[0, 1] for j in range(MA.shape[1])])
    noi = np.var(MA - MB, 0)/4
    SA, SB = MA[:, RSEL].sum(1), MB[:, RSEL].sum(1)
    cs = np.cov(SA, SB)[0, 1]
    log(f'\n{k}: {len(fi)} faint columns, {len(T)} blocks')
    log(f'  per row per block (rows 8-23): common signal rms {np.sqrt(np.clip(sig, 0, None)).round(1).tolist()}')
    log(f'                                 noise rms (half)   {np.sqrt(noi).round(1).tolist()}')
    log(f'  trace sum: common signal rms {np.sqrt(max(cs, 0)):.1f}, noise rms (half) {np.sqrt(np.var(SA - SB)/4):.1f} '
        f'DN per column; slow part (+-5 blocks) {np.std(runmean(MF, 5)[:, RSEL].sum(1)):.1f}')

    Xa = R[:, :2, RSEL].astype(float)
    pk = np.median(Xa[oot], 0).max(1)
    ok = (pk[1] < 3e4) & (pk[0] > 1e3) & ~hot

    def depths(M):
        X = Xa[..., ok] - M[:, None, RSEL, None]
        u = X/SC_L
        Y = (u + sum(c*u**(nn + 2) for nn, c in enumerate(E)))*SC_L
        Gc = gains(Y, 1).sum(2)
        d = [amp(Gc[:, g]/np.median(Gc[oot, g], 0), T, p) for g in range(2)]
        return d, np.median(Gc[oot, 0], 0)

    res = {}
    for name, M in [('none', 0*MF), ('row offset per block, all faint', MF),
                    ('row offset per block, half A', MA), ('row offset per block, half B', MB),
                    ('row offset, +-5-block mean', runmean(MF, 5)), ('row offset, +-25-block mean', runmean(MF, 25))]:
        d, G1c = depths(M)
        dd, sd = d[0][0] - d[1][0], np.hypot(d[0][1], d[1][1])
        w = 1/sd**2
        D = np.median(d[1][0])
        Bm = np.stack([np.ones_like(G1c), -D/G1c], 1)
        cb, *_ = np.linalg.lstsq(Bm*np.sqrt(w)[:, None], dd*np.sqrt(w), rcond=None)
        ecb = np.sqrt(np.diag(np.linalg.inv((Bm*w[:, None]).T @ Bm)))
        res[name] = np.sum(w*dd)/w.sum()
        log(f'  {name:32s}: dd weighted {np.sum(w*dd)/w.sum()*1e6:+5.0f} +- {1e6/np.sqrt(w.sum()):.0f} ppm, '
            f'faint (G1 < 1e4) {np.sum((w*dd)[G1c < 1e4])/w[G1c < 1e4].sum()*1e6:+5.0f}, bright (G1 >= 1.5e4, '
            f'{(G1c >= 1.5e4).sum()} cols) {np.sum((w*dd)[G1c >= 1.5e4])/max(w[G1c >= 1.5e4].sum(), 1e-30)*1e6:+5.0f} '
            f'+- {1e6/np.sqrt(max(w[G1c >= 1.5e4].sum(), 1e-30)):.0f}; '
            f'additive b {cb[1]:+5.0f} +- {ecb[1]:.0f} DN, c {cb[0]*1e6:+4.0f} ppm; '
            f'group-2 depth {np.median(d[1][0])*1e6:.0f} ppm ({ok.sum()} cols)')
    log(f'  halves A vs B differ by {(res["row offset per block, half A"] - res["row offset per block, half B"])*1e6:+.0f}'
        ' ppm (noise of the correction itself)')
(OUT/f'group1_rowoffset_{TAG}{SUF}.txt').write_text('\n'.join(lines) + '\n')
