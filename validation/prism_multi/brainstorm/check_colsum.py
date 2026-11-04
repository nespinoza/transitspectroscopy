"""Differential depth from column sums per read: transfers between rows cancel in the sum, so J of
the sum depends only on what is lost or not recorded. Per bin and read, and jointly."""

import numpy as np

T = 'runs/prism_multi/brainstorm/'
for kind in ('stage2', 'stage6'):
    d = np.load(T + f'diff_{kind}.npz')
    J, y, var, xo, use, full, r0 = (
        d['J'],
        d['y'],
        d['var'],
        d['xo'],
        d['use'],
        d['full'],
        int(d['r0']),
    )
    kept, bins, soss, cut = d['kept'], d['bins'], d['soss'], d['cut']
    K, nr, nc = xo.shape
    rows = slice(10 - r0, 21 - r0)
    good = use[rows]  # (rows, cols)
    # sums over the same pixels; J per bin
    ys = (y[:, rows] * good).sum(1)  # (reads, cols)
    Js = (J[:, :, rows] * good).sum(2)  # (bins, reads, cols)
    vs = (var[:, rows] * good).sum(1)
    yi = np.diff(np.r_[np.zeros((1, nc)), ys], axis=0)
    Ji = np.diff(np.concatenate([np.zeros((len(bins), 1, nc)), Js], 1), axis=1)
    print(
        f'=== {kind}: per read k, depth from the increments of column sums, per bin (ppm); '
            f'soss, cut last'
    )
    cb = d['column_bin']
    D = np.zeros((len(bins), K))
    E = np.zeros((len(bins), K))
    for a, b in enumerate(bins):
        m = cb == b
        m[0] = m[-1] = False
        for k in range(K):
            yy, jj, vv = yi[k, m].sum(), Ji[a, k, m].sum(), vs[k, m].sum()
            D[a, k], E[a, k] = yy / jj * 1e6, np.sqrt(vv) / abs(jj) * 1e6
    for a, b in enumerate(bins):
        print(
            f'{d["edges"][b]:.2f} '
            + ' '.join(f'{D[a, k]:7.0f}+-{E[a, k]:4.0f}' for k in range(K))
            + f'   {soss[a] * 1e6:6.0f} {cut[a]:6.0f}'
        )
    for label, reads in (
        ('reads 0', [0]),
        ('reads 0,1', [0, 1]),
        ('reads 0-2', [0, 1, 2]),
        ('reads 0-3', [0, 1, 2, 3]),
        ('all reads', list(range(K))),
    ):
        de, er = [], []
        for a, b in enumerate(bins):
            m = cb == b
            m[0] = m[-1] = False
            w = 1 / vs[reads][:, m]
            jj, yy = Ji[a][reads][:, m], yi[reads][:, m]
            de.append((w * jj * yy).sum() / (w * jj * jj).sum() * 1e6)
            er.append(1 / np.sqrt((w * jj * jj).sum()) * 1e6)
        de, er = np.array(de), np.array(er)
        res = de - soss * 1e6
        print(
            f'  {label:10s} depth - SOSS mean {res.mean():6.0f} rms {res.std():5.0f}; median '
                f'err {np.median(er):4.0f}'
        )
    c = cut - soss * 1e6
    print(f'  cut: mean {c.mean():.0f} rms {c.std():.0f}')
