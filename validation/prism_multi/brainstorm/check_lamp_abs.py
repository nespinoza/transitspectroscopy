"""Absolute prediction with the lamp law on the visits whose cores never saturate, for comparison
with the static map: light from the reads with linear charge below 10 kDN (at least two reads);
predicted: reads with linear charge above that. Median |error|/increment, columns 100-112, rows
10-20.""" 
import glob, numpy as np, os
from astropy.io import fits

T = 'runs/prism_multi/brainstorm/'
RUN = 'runs/prism_multi'
SC = 6e4
OOT = {
    'kepler51': ('kepler51_04101', [(500, 4800), (10300, 10700)]),
    'toi3714': ('toi3714_04101', [(500, 5500), (11000, 16700)]),
    'wd0145': ('wd0145_03101', [(60, 467)]),
    'toi3984': ('toi3984_04101', [(500, 7500), (14000, 18105)]),
    'kepler167': ('kepler167_04101', [(500, 22368)]),
}


def load(p, rng):
    rs, fi = [], []
    for f in sorted(glob.glob(f'{RUN}/ramps_{p}_*.npz')):
        a = np.load(f)
        rs.append(a['ramps'].astype(np.float32))
        fi.append(a['first_int'])
        rows, cols, block = a['rows'], a['cols'], int(a['block'])
    R, fi = np.concatenate(rs), np.concatenate(fi)
    m = np.any([(fi >= lo) & (fi + block <= hi) for lo, hi in rng], axis=0)
    return np.median(R[m], axis=0), rows, cols


e_lamp = np.load(T + 'lamp_own_curve.npy')
CR = os.path.expanduser('~/crds_cache/references/jwst/nirspec')
lin = fits.getdata(f'{CR}/jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)
gx = np.linspace(0, 1.3, 3001)


def make(e):
    lx = gx + sum(c * gx ** (n + 2) for n, c in enumerate(e))
    return (lambda s: np.interp(s / SC, lx, gx) * SC), (
        lambda x: (x / SC + sum(c * (x / SC) ** (n + 2) for n, c in enumerate(e))) * SC
    )


xs = np.linspace(500, 5.3e4, 120)
idx = [(i, j) for i in range(64 + 10, 64 + 21) for j in range(1024 + 100, 1024 + 113)]
Lm = np.mean(
    [sum(lin[k, i, j] * xs**k for k in range(1, lin.shape[0])) / lin[1, i, j] for i, j in idx],
    axis=0,
)
Z = np.stack([(xs / SC) ** n for n in range(2, 7)], 1)
e_24 = np.linalg.lstsq(Z, Lm / SC - xs / SC, rcond=None)[0]
a1 = float(np.load(T + 'lamp_test.npz')['a'][0])


def forward(lam, tt, g, a):
    Q = lam[None] * tt
    Q2 = Q**2
    S = Q - a / 4 * (2 * Q2 - np.roll(Q2, 1, 1) - np.roll(Q2, -1, 1))
    return g(S)


print('visit: median |error|/increment of the predicted reads (n), by model')
for t_, (p, rng) in OOT.items():
    x, rows, cols = load(p, rng)
    K = x.shape[0]
    t = np.arange(1, K + 1.0)[:, None, None]
    Dd = np.diff(np.r_[np.zeros((1,) + x.shape[1:]), x], axis=0)
    rsel = (rows >= 10) & (rows <= 20)
    csel = (cols >= 100) & (cols <= 112)
    txt = []
    for nm, e, a in (
        ('0024 mean', e_24, 0.0),
        ('0024 mean + lamp sharing', e_24, a1),
        ('lamp own', e_lamp, 0.0),
        ('lamp own + lamp sharing', e_lamp, a1),
    ):
        g, L = make(e)
        # first light: linearised increments of the second read
        lam = np.maximum(L(np.maximum(x[1], 1.0)) - L(np.maximum(x[0], 1.0)), 1.0)
        for _ in range(6):
            q = lam[None] * t
            early = (q < 1e4) | (np.arange(K)[:, None, None] < 2)
            early[0] = False  # the first increment carries the bias
            md = np.diff(np.r_[np.zeros((1,) + x.shape[1:]), forward(lam, t, g, a)], axis=0)
            lam = (
                lam
                * np.where(early, Dd, 0).sum(0)
                / np.maximum(np.where(early, md, 0).sum(0), 1e-3)
            )
        q = lam[None] * t
        md = np.diff(np.r_[np.zeros((1,) + x.shape[1:]), forward(lam, t, g, a)], axis=0)
        pred = (q >= 1e4) & (np.arange(K)[:, None, None] >= 2)
        s = pred[:, rsel][:, :, csel]
        err = np.abs((Dd - md) / np.maximum(md, 50.0))[:, rsel][:, :, csel]
        txt.append(f'{nm}: {100 * np.median(err[s]):.2f}%')
    print(f'{t_:10s} (n {s.sum():4d}): ' + '; '.join(txt))
