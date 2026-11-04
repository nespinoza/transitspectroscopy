"""Soft use of the reads: each increment's weight includes the error of the fit's response
(sd = f |J| delta), f per class, instead of a hard group cut. Also the J error map per row, read."""

import numpy as np

T = 'runs/prism_multi/brainstorm/'
DREF = 22700e-6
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
    zero = np.zeros((1, nr, nc))
    yi = np.diff(np.r_[zero, y], axis=0)
    Ji = np.diff(np.concatenate([np.zeros((len(bins), 1, nr, nc)), J], 1), axis=1)
    Jall = Ji.sum(0)
    rowsel = np.zeros((nr, nc), bool)
    rowsel[10 - r0 : 21 - r0] = True
    base = np.broadcast_to(use & rowsel, (K, nr, nc))
    grp = np.arange(K)[:, None, None] * np.ones((1, nr, nc))
    keptm = grp < np.maximum(kept, 1)[None]
    print(f'=== {kind}')

    def est(f_in, f_out, label):
        f = np.where(keptm, f_in, f_out)
        ve = var + (f * DREF * Jall) ** 2
        w = base / ve
        A = np.einsum('aklm,bklm,klm->ab', Ji, Ji, w)
        B = np.einsum('aklm,klm,klm->a', Ji, yi, w)
        de = np.linalg.solve(A, B) * 1e6
        # noise of the estimate: photon noise only, sandwich
        C = np.linalg.inv(A)
        noise = np.sqrt(np.diag(C @ np.einsum('aklm,bklm,klm->ab', Ji, Ji, w * w * var) @ C)) * 1e6
        res = de - soss * 1e6
        print(
            f'  sd(J)/J kept {f_in:5.3f}, other {f_out:5.2f}: depth - SOSS mean '
                f'{res.mean():6.0f} rms {res.std():5.0f}; '
            f'photon noise (median) {np.median(noise):4.0f}; depths '
                f'{np.round(de).astype(int).tolist()}'
        )

    for fi, fo in (
        (0.0, 1e3),
        (0.0, 0.0),
        (0.0, 0.05),
        (0.0, 0.1),
        (0.0, 0.2),
        (0.0, 0.5),
        (0.02, 0.1),
        (0.02, 0.2),
        (0.02, 0.5),
        (0.05, 0.2),
        (0.05, 0.5),
        (0.05, 1.0),
    ):
        est(fi, fo, '')
    print(
        '  J map, data over model (y/DREF)/G per row (columns) and read, median over the '
            'window; last: mean increment/kDN'
    )
    G = J.sum(0)
    for r in range(11, 20):
        i = r - r0
        ratio = [
            (y[k, i, 1:-1] / DREF / np.where(np.abs(G[k, i, 1:-1]) > 300, G[k, i, 1:-1], np.nan))
            for k in range(K)
        ]
        print(f'   {r}: ' + ' '.join(f'{np.nanmedian(a):6.3f}' for a in ratio))
