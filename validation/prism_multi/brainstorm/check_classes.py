"""J error by charge state, and the differential estimator on subsets of reads."""

import sys, numpy as np

T = 'runs/prism_multi/brainstorm/'
DREF = 22700e-6  # flat-bottom depth of the cut over these bins (mean), reference
for kind in ('stage2', 'stage6', 'static'):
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
    plate = xo >= full[None] - 1500.0
    start_p = np.r_[np.zeros((1, nr, nc), bool), plate[:-1]]

    def nbr(a):
        o = np.zeros_like(a)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            o |= np.roll(np.roll(a, dy, 1), dx, 2)
        return o

    n_start, n_end = nbr(start_p), nbr(plate)
    xstart = np.r_[zero, xo[:-1]]
    grp = np.arange(K)[:, None, None] * np.ones((1, nr, nc))
    keptm = grp < np.maximum(kept, 1)[None]
    classes = {
        'kept reads (pre hand-off), group 0': keptm & (grp == 0),
        'kept reads, groups 1+': keptm & (grp > 0),
        'not kept, no 4-neighbour full, own <40k': ~keptm & ~n_end & (xo < 4e4),
        'not kept, no 4-neighbour full, own >=40k, not full': ~keptm
        & ~n_end
        & (xo >= 4e4)
        & ~plate,
        'neighbour fills during the read (transition)': n_end & ~n_start & ~plate,
        'neighbour full before and after, own <40k (steady)': n_start & (xo < 4e4),
        'neighbour full before and after, own 40k+, not at plateau': n_start & (xo >= 4e4) & ~plate,
        'own fills during the read': plate & ~start_p,
        'own full before and after': plate & start_p,
    }
    print(
        f'=== {kind}: y = d J; ratio = weighted slope / {DREF * 1e6:.0f} ppm; per class n, '
            f'ratio, its statistical sd; chi2/obs at DREF, share of Sum w J^2'
    )
    tot = ((Jall**2 / var)[base]).sum()
    for name, m in classes.items():
        m = m & base
        if m.sum() == 0:
            continue
        w = 1 / var[m]
        s = (w * yi[m] * Jall[m]).sum() / np.maximum((w * Jall[m] ** 2).sum(), 1e-30)
        sd = 1 / np.sqrt(np.maximum((w * Jall[m] ** 2).sum(), 1e-30))
        z = (yi[m] - DREF * Jall[m]) / np.sqrt(var[m])
        print(
            f'{name:58s} n {m.sum():4d} ratio {s / DREF:7.3f} +- {sd / DREF:6.3f} chi2/obs '
                f'{np.mean(z**2):9.1f} med|z| {np.median(np.abs(z)):6.2f} info share '
                    f'{(w * Jall[m] ** 2).sum() / tot:5.2f}'
        )

    # estimator on subsets
    def est(mask, label):
        w = mask / var
        A = np.einsum('aklm,bklm,klm->ab', Ji, Ji, w)
        B = np.einsum('aklm,klm,klm->a', Ji, yi, w)
        de = np.linalg.solve(A, B) * 1e6
        er = np.sqrt(np.diag(np.linalg.inv(A))) * 1e6
        res = de - soss * 1e6
        print(
            f'  {label:62s} depth - SOSS mean {res.mean():6.0f} rms {res.std():5.0f}; median '
                f'err {np.median(er):4.0f}; n {mask.sum()}'
        )

    allm = base
    trans = (
        classes['neighbour fills during the read (transition)']
        | classes['own fills during the read']
    )
    est(allm, 'all reads')
    est(allm & ~classes['own full before and after'], 'all but full pixels')
    est(allm & ~trans, 'no transition increments')
    est(allm & keptm, 'kept reads (pre hand-off)')
    est(
        allm & (keptm | classes['neighbour full before and after, own <40k (steady)']),
        'kept + steady neighbours',
    )
    est(allm & (keptm | classes['not kept, no 4-neighbour full, own <40k']), 'kept + far from full')
    est(
        allm
        & (
            keptm
            | classes['not kept, no 4-neighbour full, own <40k']
            | classes['neighbour full before and after, own <40k (steady)']
        ),
        'kept + far + steady',
    )
