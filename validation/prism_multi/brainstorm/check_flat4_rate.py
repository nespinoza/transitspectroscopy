"""Uniform light at a stellar rate (FLAT4, ~24 kDN per group, two reads) against the slow lamp ramps
(FLAT5, 0.44 kDN per group): is the own curve the same? Ratio read 1 over read 0 against read 0."""

import os, glob, numpy as np
from astropy.io import fits

T = 'runs/prism_multi/brainstorm/'
LAMP = T + 'lamp'
CR = os.path.expanduser('~/crds_cache/references/jwst/nirspec')
SC = 6e4
for fs in sorted(glob.glob(f'{LAMP}/jw*_01203_*.fits')):
    c = fits.getdata(fs, 'SCI').astype(np.float32)
    hd = fits.getheader(fs)
    sb = fits.getdata(f'{CR}/jwst_nirspec_superbias_0299.fits', 'SCI').astype(np.float32)
    print(os.path.basename(fs), hd.get('DATE-OBS'), 'superbias dims', sb.shape)
    m = np.median(c, axis=0) - sb
    # background per group and column: dark rows at the edge of the subarray
    bg = np.median(m[:, list(range(0, 4)) + list(range(28, 32))], axis=1, keepdims=True)
    m = m - bg
    X0, X1 = m[0], m[1]
    rows = np.arange(10, 20)
    print(' dark-row level per group', np.round(np.median(bg, axis=(1, 2)), 1))
    x0, x1 = X0[rows].ravel(), X1[rows].ravel()
    e_lamp = np.load(T + 'lamp_own_curve.npy')
    lin = fits.getdata(f'{CR}/jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)
    xs = np.linspace(500, 5.3e4, 120)
    idx = [(i, j) for i in range(64 + 10, 64 + 20) for j in range(1024 + 118, 1024 + 194, 3)]
    Lm = np.mean(
        [sum(lin[k, i, j] * xs**k for k in range(1, lin.shape[0])) / lin[1, i, j] for i, j in idx],
        axis=0,
    )
    Z = np.stack([(xs / SC) ** n for n in range(2, 7)], 1)
    e_24 = np.linalg.lstsq(Z, Lm / SC - xs / SC, rcond=None)[0]
    lin22 = fits.getdata(f'{CR}/jwst_nirspec_linearity_0022.fits', 'COEFFS').astype(float)
    idx22 = [(i - 64 + 958, j) for i, j in idx]
    Lm22 = np.mean(
        [
            sum(lin22[k, i, j] * xs**k for k in range(1, lin22.shape[0])) / lin22[1, i, j]
            for i, j in idx22
        ],
        axis=0,
    )
    e_22 = np.linalg.lstsq(Z, Lm22 / SC - xs / SC, rcond=None)[0]
    gx = np.linspace(0, 1.3, 6001)

    def ratio_curve(e, tau):
        lx = gx + sum(c_ * gx ** (n + 2) for n, c_ in enumerate(e))

        def f(x):
            q = x / SC + sum(c_ * (x / SC) ** (n + 2) for n, c_ in enumerate(e))
            lam = q / (1 + tau)
            return np.interp(lam * (2 + tau), lx, gx) / (x / SC)

        return f

    # tau from the faint columns
    faint = (x0 > 800) & (x0 < 2500)
    rf = np.median(x1[faint] / x0[faint])
    print(' X1/X0 at X0 of 0.8-2.5 kDN:', round(float(rf), 4), 'n', faint.sum())
    edges = [
        800,
        1500,
        2500,
        4000,
        6000,
        8000,
        10000,
        12000,
        14000,
        16000,
        18000,
        20000,
        22000,
        24000,
        26000,
        28000,
    ]
    print(
        ' X0 (kDN), n, X1/X0 data; tau fitted so that the lamp own curve matches the 1-4 kDN '
            'bin; models at that tau:'
    )
    # choose tau per curve at low level
    from scipy.optimize import brentq

    low = (x0 > 1000) & (x0 < 4000)
    target = np.median(x1[low] / x0[low])
    xref = np.median(x0[low])
    taus = {}
    for nm, e in (('lamp', e_lamp), ('0024', e_24), ('0022', e_22)):
        taus[nm] = brentq(lambda tau: ratio_curve(e, tau)(np.array(xref)) - target, -0.3, 0.5)
    print(' tau', {k: round(v, 4) for k, v in taus.items()})
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (x0 >= lo) & (x0 < hi)
        if k.sum() < 8:
            continue
        xm = np.median(x0[k])
        r = np.median(x1[k] / x0[k])
        print(
            f'  {xm / 1e3:6.2f}  {k.sum():4d}  data {r:.4f}  lamp '
                f'{float(ratio_curve(e_lamp, taus["lamp"])(np.array(xm))):.4f}  0024 '
                    f'{float(ratio_curve(e_24, taus["0024"])(np.array(xm))):.4f}  0022 '
                        f'{float(ratio_curve(e_22, taus["0022"])(np.array(xm))):.4f}   X1 '
                            f'{np.median(x1[k]) / 1e3:.1f} kDN'
        )
